#!/bin/bash
# The int8 SNAPSHOT (v0.9.4): the float32 model trains all the time; what answers is an int8 copy of a snapshot of it, at most `ctl serve int8-every HOURS` old.
#  1) a first snapshot is made by itself (the trainer holds still for a moment, the nodes make their int8 copies of that one version) and the leader serves it while training goes on
#  2) after the interval a second, newer snapshot replaces it; in between the float32 model kept training (the step number grows) and questions were answered
unset SYNCZERO_NO_INT8; export SYNCZERO_BEACON=off SYNCZERO_FREE_ASKS=1
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/synczero_int8snap}; M=127.0.0.1:${SYNCZERO_HTTP_PORT:-7080}; CPIDS=""; fail=0
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
wipe_ram() { for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
rm -rf "$D"; mkdir -p "$D"; wipe_ram; trap 'kill $CPIDS $(jobs -p) 2>/dev/null; sleep 1; wipe_ram' EXIT
cat $HERE/src/*.hpp > $D/corpus.txt
$T cluster-init --dir $D/m/master --d 64 --heads 4 --layers 3 --ctx 32 --ff 192 --arch llama --kv-heads 2 --replication 2 --seed 1 > /dev/null; export SYNCZERO_OWNER_KEY=$D/m/master/owner.key
$T master --dir $D/m/master --port ${SYNCZERO_CTL_PORT:-7000} --http ${SYNCZERO_HTTP_PORT:-7080} > $D/master.log 2>&1 & CPIDS="$CPIDS $!"; sleep 0.4
for i in 1 2 3; do $T worker --name w0$i --dir $D/m/w0$i --port $((7100+i)) --master 127.0.0.1:${SYNCZERO_CTL_PORT:-7000} --threads 2 > $D/w0$i.log 2>&1 & CPIDS="$CPIDS $!"; done
for i in $(seq 1 40); do [ "$($T ctl $M health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl $M health 2>/dev/null)" = green ] || { bad "the swarm did not become green"; exit 1; }
$T ctl $M serve int8-every 0.01 > /dev/null 2>&1 && ok "snapshots every 0.01 h (36 s) for this demo"
$T dtrain --master $M --data $D/corpus.txt --steps 100000 --batch 4 --lr 3e-3 --log-every 20 > $D/train.log 2>&1 & CPIDS="$CPIDS $!"
echo "== 1) the first snapshot"
for i in $(seq 1 120); do grep -q "the int8 snapshot is version" $D/master.log && break; sleep 1; done
grep -q "the int8 snapshot is version" $D/master.log && ok "$(grep -m1 'the int8 snapshot is version' $D/master.log | cut -c1-120)" || { bad "no snapshot: $(tail -3 $D/master.log | cut -c1-150)"; exit 1; }
grep -q "holding still" $D/train.log && ok "the trainer held still for it" || bad "the trainer did not hold still"
$T ctl $M status | grep -q "serving: int8" && ok "the leader serves the int8 snapshot" || bad "not serving int8: $($T ctl $M status | grep -i serving | head -2)"
S1=$(grep -E '^step' $D/train.log | tail -1 | awk '{print $2}')
echo "== 2) the float32 model trains on; a newer snapshot comes"
for i in $(seq 1 240); do [ "$(grep -c 'the int8 snapshot is version' $D/master.log)" -ge 2 ] && break; sleep 1; done
[ "$(grep -c 'the int8 snapshot is version' $D/master.log)" -ge 2 ] && ok "a second snapshot: $(grep 'the int8 snapshot is version' $D/master.log | tail -1 | cut -c1-110)" || bad "no second snapshot"
S2=$(grep -E '^step' $D/train.log | tail -1 | awk '{print $2}')
[ "${S2:-0}" -gt "${S1:-0}" ] 2>/dev/null && ok "the float32 model trained on: step $S1 -> $S2" || bad "no training progress: $S1 -> $S2"
A=$(curl -s -m 60 localhost:${SYNCZERO_HTTP_PORT:-7080}/v1/messages -d '{"max_tokens":20,"temperature":0,"messages":[{"role":"user","content":"hello"}]}' | python3 -I -c 'import sys,json; d=json.load(sys.stdin); print(len(d["content"][0]["text"]))' 2>/dev/null)
[ "${A:-0}" -gt 0 ] && ok "a question was answered while training ($A chars)" || bad "no answer during training"
echo; [ $fail = 0 ] && echo PASS || { echo FAIL; exit 1; }
