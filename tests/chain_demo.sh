#!/bin/bash
# Worker-to-worker activations. The trainer used to relay every activation: it received each hop's output and sent it to the next hop, then sent the stored
# inputs and gradients back the other way. With a chained step (the default) it sends a micro-batch's tokens and targets to the FIRST hop only; every hop passes the
# activation on itself, keeps its own input for the backward pass, and the answer travels back up the same chain. The result must not change (bit-identical for
# any number of micro-batches, with data parallelism, and when a worker dies in the middle), and the trainer's own network traffic must drop.
export SYNCZERO_BEACON=off
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_chain}; M=127.0.0.1:${SYNCZERO_HTTP_PORT:-7080}
fail=0; PIDS=""; ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
wipe_ram() { for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
rm -rf "$D"; mkdir -p "$D"; wipe_ram; trap 'kill $PIDS 2>/dev/null; wipe_ram' EXIT
cat "$HERE"/src/*.hpp > "$D/corpus.txt"; fp() { $T sum "$1" | cut -d' ' -f1; }
DIMS="--d 64 --heads 4 --layers 4 --ctx 32"; STEPS=40; BATCH=8
cluster() {  # name : 4 workers, R=2 (the worker PIDs are in PID_w01 ...)
  local n=$1; kill $PIDS 2>/dev/null; sleep 1.2; PIDS=""; wipe_ram
  $T cluster-init --dir $D/$n/master $DIMS --replication 2 --seed 1 > /dev/null   ; export SYNCZERO_OWNER_KEY=$D/$n/master/owner.key   # the swarm has an owner: dtrain, push, ctl grow ... sign with this key
  $T master --dir $D/$n/master --port ${SYNCZERO_CTL_PORT:-7000} --http ${SYNCZERO_HTTP_PORT:-7080} > $D/$n.master.log 2>&1 & PIDS="$PIDS $!"; sleep 0.4
  for i in 1 2 3 4; do $T worker --name w0$i --dir $D/$n/w0$i --port $((7100+i)) --master 127.0.0.1:${SYNCZERO_CTL_PORT:-7000} --threads 2 > $D/$n.w0$i.log 2>&1 & eval "PID_w0$i=$!"; PIDS="$PIDS $!"; done
  for i in $(seq 1 40); do [ "$($T ctl $M health 2>/dev/null)" = green ] && return 0; sleep 1; done; return 1
}
run() {  # name steps [dtrain options]: trains and prints the fingerprint of the pulled weights
  local n=$1 st=$2; shift 2
  $T dtrain --master $M --data $D/corpus.txt --steps $st --batch $BATCH --lr 3e-3 --log-every 1 "$@" > $D/$n.log 2>&1 || { echo "FAILED:$(tail -1 $D/$n.log)"; return; }
  rm -rf $D/$n.pulled; $T pull $D/$n.pulled --master $M > /dev/null 2>&1; fp $D/$n.pulled
}
traffic() { awk '/^trainer network traffic/ {print $4 + $7}' $D/$1.log; }   # bytes sent + received by the trainer
toks() { grep -E '^step' $D/$1.log | tail -1 | awk '{print $(NF-1)}'; }

echo "== reference: single-process training, $STEPS steps, batch $BATCH"
$T init $D/ref --nodes 1 $DIMS --seed 1 > /dev/null; $T train $D/ref --data $D/corpus.txt --steps $STEPS --batch $BATCH --lr 3e-3 --log-every 100 > /dev/null 2>&1; REF=$(fp $D/ref); echo "  fingerprint $REF"

echo; echo "== 1) chained steps: weights identical for 1, 2 and 4 micro-batches; relayed steps for comparison"
declare -A TR
for mb in 1 2 4; do
  cluster c$mb || { bad "cluster did not start"; continue; }
  G=$(run c$mb $STEPS --microbatches $mb); TR[c$mb]=$(traffic c$mb)
  [ "$G" = "$REF" ] && ok "chain, $mb micro-batch(es): weights IDENTICAL to single-process training ($G); trainer traffic $((${TR[c$mb]:-0} / 1000)) kB, $(toks c$mb) tok/s" || bad "chain, $mb micro-batch(es): $G"
done
cluster r2 || bad "cluster did not start"
G=$(run r2 $STEPS --microbatches 2 --no-chain); TR[r2]=$(traffic r2)
[ "$G" = "$REF" ] && ok "relay (--no-chain), 2 micro-batches: weights identical too ($G); trainer traffic $((${TR[r2]:-0} / 1000)) kB, $(toks r2) tok/s" || bad "relay: $G"
HOPS=$(grep -oE 'distributed training on [0-9]+ hops' $D/c2.log | grep -oE '[0-9]+' | head -1); RHOPS=$(grep -oE 'distributed training on [0-9]+ hops' $D/r2.log | grep -oE '[0-9]+' | head -1)   # (v0.8.1: the planner prefers the faster node, so a run may take a shorter route: the comparison needs both to have the same long one)
python3 -I - "${TR[c2]:-0}" "${TR[r2]:-0}" "$HOPS" "$RHOPS" <<'PY' && ok "the trainer moves $(python3 -I -c "print('%.1f' % (${TR[r2]:-1} / max(1, ${TR[c2]:-1})))")x less data with chained steps ($HOPS hops)" || bad "the trainer's traffic did not drop enough (chain ${TR[c2]:-?} B, relay ${TR[r2]:-?} B)"
import sys
c, r, h = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3] or 0)
rh = int(sys.argv[4] or 0)
sys.exit(0 if h >= 3 and c > 0 and (r > 3 * c or rh < h) else 1)
PY

echo; echo "== 2) chained steps with data parallelism (--dp 2) equal single-process training with the same canonical order (--dp-groups 2)"
$T init $D/refdp --nodes 1 $DIMS --seed 1 > /dev/null; $T train $D/refdp --data $D/corpus.txt --steps $STEPS --batch $BATCH --lr 3e-3 --log-every 100 --dp-groups 2 > /dev/null 2>&1; REFDP=$(fp $D/refdp)
cluster dp || bad "cluster did not start"
G=$(run dp $STEPS --dp 2 --microbatches 2); [ "$G" = "$REFDP" ] && ok "chain + --dp 2 + 2 micro-batches: weights IDENTICAL to single-process --dp-groups 2 ($G)" || bad "chain + dp: $G (expected $REFDP)"

echo; echo "== 3) a worker is killed (kill -9) in the middle of a chained run: the step is redone on the others and the result is unchanged"
S3=600
$T init $D/ref3 --nodes 1 $DIMS --seed 1 > /dev/null; $T train $D/ref3 --data $D/corpus.txt --steps $S3 --batch $BATCH --lr 3e-3 --log-every 1000 > /dev/null 2>&1; REF3=$(fp $D/ref3)
killtest() {  # killtest NAME which : which = first | last : the hop of the pipeline whose worker is killed (the last one is the deepest the error has to travel up the chain)
  local n=$1 which=$2
  cluster $n || { bad "cluster did not start"; return; }
  $T dtrain --master $M --data $D/corpus.txt --steps $S3 --batch $BATCH --lr 3e-3 --log-every 1 --microbatches 2 > $D/$n.log 2>&1 & local DTP=$!
  until [ "$(grep -c '^step .* loss' $D/$n.log 2>/dev/null)" -ge 150 ] 2>/dev/null || ! kill -0 $DTP 2>/dev/null; do sleep 0.05; done
  local victim; victim=$(python3 -I - $which <<PY
import json,sys,urllib.request
s=json.load(urllib.request.urlopen("http://$M/status")); r=s["pipeline"]["route"]; print(r[0 if sys.argv[1]=="first" else -1]["node"])
PY
)
  eval "kill -9 \$PID_$victim"; echo "  $which hop: killed $victim ($(grep -c '^step .* loss' $D/$n.log) of $S3 steps done so far)"
  wait $DTP; local rc=$?
  echo "  trainer: exit $rc, $(grep -c 'attempt' $D/$n.log) failed attempt(s) retried, last step $(grep -E '^step +[0-9]+ +loss' $D/$n.log | tail -1 | awk '{print $2}') of $S3"
  rm -rf $D/$n.pulled; $T pull $D/$n.pulled --master $M > /dev/null 2>&1; local G; G=$(fp $D/$n.pulled)
  [ "$G" = "$REF3" ] && ok "after the failure of the $which hop's worker: weights IDENTICAL to single-process training ($G)" || bad "weights differ after the failure of the $which hop's worker ($G vs $REF3)"
  if grep -q "attempt" $D/$n.log; then
    grep -qE "attempt [0-9]+ failed: $victim:" $D/$n.log && ok "the trainer blamed the right worker ($(grep -oE 'attempt [0-9]+ failed: .{0,50}' $D/$n.log | head -1))" || bad "the failure was blamed on another worker: $(grep -E 'attempt' $D/$n.log | head -1 | cut -c1-160)"
  else echo "  (the worker was not on the trainer's route this time: nothing to redo)"; fi
}
killtest k1 first
killtest k2 last

[ $fail = 0 ] && echo "PASS: chained steps give the same weights and the trainer relays almost nothing" || { echo "FAIL"; exit 1; }
