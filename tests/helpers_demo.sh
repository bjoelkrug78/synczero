#!/bin/bash
# A computer that is simply started helps (v0.8.1). One seed node with a standing training run and NOTHING configured: replication is automatic (every node that can hold the model keeps a copy) and the run uses every
# complete copy there is (--dp auto). A second node is started with no setup of any kind: it gets a copy of every shard, and the trainer starts to use it ("training now uses 2 complete copies"). Then it is killed (the laptop is
# switched off): training goes on alone, without anybody doing anything. Checked on a swarm that starts with replication 1: the fixed factor is NOT what decides.
export SYNCZERO_BEACON=off SYNCZERO_NO_UPNP=1; unset SYNCZERO_NO_HELPERS
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_helpers}; M=127.0.0.1:${SYNCZERO_HTTP_PORT:-7080}; fail=0; WP=(); MP=""; TP=""
DIMS="--d 64 --heads 4 --layers 3 --ctx 32"
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
wipe_all() { for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
cleanup() { kill $TP $MP ${WP[@]} 2>/dev/null; sleep 1; wipe_all; }
trap cleanup EXIT
rm -rf "$D"; mkdir -p "$D/corpus"; wipe_all
cat "$HERE"/src/*.hpp > "$D/corpus/a.txt"
$T cluster-init --dir $D/master $DIMS --replication 1 --seed 1 > /dev/null; export SYNCZERO_OWNER_KEY=$D/master/owner.key
$T master --dir $D/master --port ${SYNCZERO_CTL_PORT:-7000} --http ${SYNCZERO_HTTP_PORT:-7080} > $D/master.log 2>&1 & MP=$!; sleep 0.4
worker() { $T worker --name w0$1 --dir $D/w0$1 --port $((7100+$1)) --master 127.0.0.1:${SYNCZERO_CTL_PORT:-7000} --threads 2 --no-api > $D/w0$1.log 2>&1 & WP[$1]=$!; }
worker 1
for i in $(seq 1 40); do [ "$($T ctl $M health 2>/dev/null)" = green ] && break; sleep 1; done
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
steps() { grep -c '^step .* loss' $D/run.out 2>/dev/null; }
copies2() { curl -s http://$M/status | jget "sum(1 for s in d['shards'] if sum(1 for c in s['copies'] if c['alive'] and c['fresh'])>=2)"; }
echo "== 1) the seed alone: a standing run, replication 1, nothing else set"
$T dtrain --master $M --data $D/corpus --steps 0 --batch 8 --lr 3e-3 --log-every 1 --snapshot-every 40 --repair-every 20 > $D/run.out 2>&1 & TP=$!
for i in $(seq 1 60); do [ "$(steps)" -ge 8 ] 2>/dev/null && break; sleep 1; done
[ "$(steps)" -ge 8 ] && ok "training runs on one node ($(steps) steps)" || { bad "no training: $(tail -3 $D/run.out | cut -c1-150)"; exit 1; }
curl -s http://$M/status | jget "'replication R=%s, automatic: %s' % (d['replication'], d.get('replication_auto'))" | sed 's/^/  /'
echo "== 2) a second computer is started - no setup of any kind"
worker 2
for i in $(seq 1 150); do grep -q "uses 2 complete cop" $D/run.out && break; sleep 1; done
for i in $(seq 1 40); do [ "$(copies2)" = 5 ] && break; sleep 1; done
[ "$(copies2)" = 5 ] && ok "it holds a copy of every shard (5 of 5 shards have two fresh copies) although the replication factor is 1" || bad "copies: $(copies2) of 5; $(curl -s http://$M/status | jget "d['replication_now']")"
grep -q "uses 2 complete cop" $D/run.out && ok "the trainer uses it: $(grep -m1 'uses 2 complete' $D/run.out)" || bad "the helper was not used: $(grep -E 'repair|uses' $D/run.out | tail -3 | cut -c1-150)"
S1=$(steps); sleep 15; S2=$(steps); [ "$S2" -gt "$S1" ] && ok "and training goes on with it ($S1 -> $S2 steps in 15 s)" || bad "training stalled with the helper ($S1 -> $S2)"
echo "== 3) the helper is switched off (kill -9)"
kill -9 ${WP[2]} 2>/dev/null; S1=$(steps)
for i in $(seq 1 90); do [ "$(steps)" -gt $((S1 + 4)) ] 2>/dev/null && break; sleep 1; done
[ "$(steps)" -gt $((S1 + 4)) ] && ok "training goes on alone ($S1 -> $(steps) steps), nobody did anything" || bad "training did not go on: $(tail -3 $D/run.out | cut -c1-160)"
grep -q "uses 1 complete cop" $D/run.out && ok "$(grep 'uses 1 complete' $D/run.out | tail -1)" || ok "(the trainer did not need to say so: it had stopped using the helper already)"
kill -TERM $TP 2>/dev/null; for i in $(seq 1 60); do kill -0 $TP 2>/dev/null || break; sleep 1; done
kill -0 $TP 2>/dev/null && bad "the trainer did not stop on SIGTERM" || ok "a clean stop"
echo; [ $fail = 0 ] && echo "PASS: a computer that is simply started helps, and nothing breaks when it leaves" || { echo "FAIL"; exit 1; }
