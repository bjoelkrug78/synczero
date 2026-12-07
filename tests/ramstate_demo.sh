#!/bin/bash
# Training state in RAM. (1) The disk is written far less than with a commit to disk at every step. (2) Losing the RAM state (a reboot) costs only the
# steps since the last snapshot, and the final weights are STILL bit-identical to single-process training: after a reboot of every worker, and after a
# reboot of most of them (a shard with no surviving RAM copy forces everybody back to the newest snapshot every shard has). "Reboot" = kill -9 and
# delete the worker's RAM directory (what a real reboot does to tmpfs).
export SYNCZERO_BEACON=off
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_ramstate}; M=127.0.0.1:${SYNCZERO_HTTP_PORT:-7080}
DIMS="--d 64 --heads 4 --layers 3 --ctx 32"; STEPS=300; BATCH=4; SNAP=25; fail=0
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D"; WP=(); MP=""
cleanup() { kill $MP ${WP[@]} 2>/dev/null; wipe_all; }
wipe_ram_of() { for d in /dev/shm/synczero-*; do [ "$(head -1 "$d/owner" 2>/dev/null)" = "$1" ] && rm -rf "$d"; done; }   # the RAM directory of the worker whose data directory is $1
wipe_all() { for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT; wipe_all
cat "$HERE"/src/*.hpp > "$D/corpus.txt"
fp() { $T sum "$1" | cut -d' ' -f1; }
worker() { $T worker --name w0$2 --dir $D/$1/w0$2 --port $((7100+$2)) --master 127.0.0.1:${SYNCZERO_CTL_PORT:-7000} --threads 2 > $D/$1.w0$2.log 2>&1 & WP[$2]=$!; }
start_cluster() {
  kill $MP ${WP[@]} 2>/dev/null; sleep 1.2; wipe_all
  $T cluster-init --dir $D/$1/master $DIMS --replication 2 --seed 1 > /dev/null   ; export SYNCZERO_OWNER_KEY=$D/$1/master/owner.key   # the swarm has an owner: dtrain, push, ctl grow ... sign with this key
  $T master --dir $D/$1/master --port ${SYNCZERO_CTL_PORT:-7000} --http ${SYNCZERO_HTTP_PORT:-7080} > $D/$1.master.log 2>&1 & MP=$!; sleep 0.4
  for i in 1 2 3 4; do worker $1 $i; done
  for i in $(seq 1 40); do [ "$($T ctl $M health 2>/dev/null)" = green ] && return 0; sleep 1; done; echo "cluster did not become green"; return 1
}
written() { sync; local t=0; for p in ${WP[@]}; do t=$((t + $(awk '/^write_bytes/ {print $2}' /proc/$p/io 2>/dev/null || echo 0))); done; echo $t; }
DT() { $T dtrain --master $M --data $D/corpus.txt --batch $BATCH --lr 3e-3 --log-every 1 --snapshot-every $SNAP --steps ${STEPS_RUN:-$STEPS} "$@"; }
pulled() { local d=$D/$1_pulled; rm -rf $d; $T pull $d --master $M > /dev/null 2>&1 && fp $d || echo "PULL-FAILED"; }
steps_logged() { grep -c '^step .* loss' "$1" 2>/dev/null; }

echo "== reference: single-process training, $STEPS steps"
$T init $D/ref --nodes 1 $DIMS --seed 1 > /dev/null; $T train $D/ref --data $D/corpus.txt --steps $STEPS --batch $BATCH --lr 3e-3 --log-every 100 > /dev/null 2>&1; REF=$(fp $D/ref); echo "  fingerprint $REF"

echo; echo "== 1) disk writes: a commit to disk at every step versus the working state in RAM (100 steps)"
start_cluster d || exit 1; B0=$(written); STEPS_RUN=100 DT --no-ram > $D/d.out 2>&1; B1=$(written); DISK=$((B1 - B0))
start_cluster r || exit 1; B0=$(written); STEPS_RUN=100 DT > $D/r.out 2>&1; B1=$(written); RAM=$((B1 - B0))
echo "  per-step disk commits: $((DISK / 1000000)) MB written by the workers; RAM state with a snapshot every $SNAP steps: $((RAM / 1000000)) MB"
[ $RAM -gt 0 ] && [ $((RAM * 4)) -lt $DISK ] && ok "the workers wrote $((DISK / RAM))x less to disk (and ended with the model on disk: $(grep -c 'TRESTORE\|snapshot' $D/r.out) snapshot messages)" || bad "RAM mode did not cut disk writes enough ($RAM vs $DISK)"

echo; echo "== 2) every worker is rebooted in the middle of training (RAM state gone), the trainer is killed with it"
start_cluster a || exit 1
( exec $T dtrain --master $M --data $D/corpus.txt --steps $STEPS --batch $BATCH --lr 3e-3 --log-every 1 --snapshot-every $SNAP ) > $D/a1.out 2>&1 & TP=$!
until [ "$(steps_logged $D/a1.out)" -ge 170 ] 2>/dev/null || ! kill -0 $TP 2>/dev/null; do sleep 0.05; done; kill -9 $TP 2>/dev/null; wait $TP 2>/dev/null
N1=$(steps_logged $D/a1.out); echo "  trainer killed after $N1 steps; now every worker is killed and its RAM directory deleted"
kill -9 ${WP[@]} 2>/dev/null; wait ${WP[@]} 2>/dev/null; wipe_all; sleep 1
for i in 1 2 3 4; do worker a $i; done
for i in $(seq 1 40); do [ "$($T ctl $M health 2>/dev/null)" = green ] && break; sleep 1; done
DT > $D/a2.out 2>&1; grep -E "restoring|^distributed" $D/a2.out | cut -c1-150 | sed 's/^/  /'
G=$(pulled a); [ "$G" = "$REF" ] && ok "after losing ALL RAM state the run ended with weights IDENTICAL to single-process training ($G)" || bad "weights differ after the reboot ($G vs $REF)"

echo; echo "== 3) three of four workers are rebooted (survivors are ahead; a shard may have no surviving RAM copy)"
start_cluster b || exit 1
( exec $T dtrain --master $M --data $D/corpus.txt --steps $STEPS --batch $BATCH --lr 3e-3 --log-every 1 --snapshot-every $SNAP ) > $D/b1.out 2>&1 & TP=$!
until [ "$(steps_logged $D/b1.out)" -ge 170 ] 2>/dev/null || ! kill -0 $TP 2>/dev/null; do sleep 0.05; done; kill -9 $TP 2>/dev/null; wait $TP 2>/dev/null
# the survivor: the worker that holds the fewest shards
SURV=$(curl -s http://$M/status | python3 -I -c 'import sys,json; d=json.load(sys.stdin); print(min(d["nodes"], key=lambda n: len(n["shards"]))["name"][-1])')
echo "  trainer killed after $(steps_logged $D/b1.out) steps; workers rebooted: all but w0$SURV"
for i in 1 2 3 4; do [ $i != $SURV ] && { kill -9 ${WP[$i]} 2>/dev/null; wait ${WP[$i]} 2>/dev/null; wipe_ram_of "$D/b/w0$i"; }; done; sleep 1
for i in 1 2 3 4; do [ $i != $SURV ] && worker b $i; done
for i in $(seq 1 40); do [ "$($T ctl $M health 2>/dev/null)" = green ] && break; sleep 1; done
DT > $D/b2.out 2>&1; grep -E "restoring|^distributed" $D/b2.out | cut -c1-150 | sed 's/^/  /'
G=$(pulled b); [ "$G" = "$REF" ] && ok "the run ended with weights IDENTICAL to single-process training ($G)" || bad "weights differ after the partial reboot ($G vs $REF)"
grep -q "restoring the snapshot" $D/b2.out && ok "a shard had lost its RAM state, so everybody went back to the newest snapshot every shard has" || echo "  (no shard lost all its RAM copies this time: the survivors' state was used as it was)"
[ $fail = 0 ] && echo "PASS: RAM-resident training writes little and survives losing its RAM state" || { echo "FAIL"; exit 1; }
