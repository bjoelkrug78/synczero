#!/bin/bash
# Splitting an overloaded expert by itself (docs/EXPERTS.md): the seed posts what each expert is expert in; the swarm's own training, at a publish, sees that an expert takes more than split-balance times its fair share and splits it
# (a new expert, a copy of that one, in every block). Here split-balance is set so low that it always happens, to see the whole path: 4 experts -> 5, the model keeps answering and training goes on.
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47546} SYNCZERO_CTL_PORT=${SYNCZERO_CTL_PORT:-17746} SYNCZERO_HTTP_PORT=${SYNCZERO_HTTP_PORT:-17745} SYNCZERO_NO_UPNP=1 SYNCZERO_NO_HELPERS=1
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/synczero_split}; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 1; for p in $(ps -eo pid,args | grep "[s]ynczero.* $D/" | awk '{print $1}'); do kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; true; }
trap cleanup EXIT
for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done
rm -rf "$D"; mkdir -p "$D/home"; export HOME=$D/home; cat $HERE/src/model.hpp $HERE/src/master.hpp $HERE/src/net.hpp $HERE/README.md > $D/corpus.txt
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
$T node --dir $D/n1 --disk 1G --ram 256M --threads 2 --new --d 64 --heads 4 --layers 2 --ctx 32 --ff 128 --experts 4 --topk 2 --replication 2 > $D/n1.log 2>&1 & NP[1]=$!
for i in $(seq 1 60); do [ -s $D/n1/api.port ] && break; sleep 1; done; API=127.0.0.1:$(cat $D/n1/api.port); export SYNCZERO_OWNER_KEY=$D/n1/owner.key
$T node --dir $D/n2 --disk 1G --ram 256M --threads 2 > $D/n2.log 2>&1 & NP[2]=$!
for i in $(seq 1 90); do [ "$($T ctl $API health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl $API health)" = green ] && ok "a swarm of two nodes with 4 experts, green" || { bad "not green"; exit 1; }
$T data add $D/corpus.txt --chunk 64K --master $API > /dev/null 2>&1; $T ctl $API train off > /dev/null 2>&1; sleep 2
$T experts profile --master $API --chunks 6 --chunk-windows 2 --post --dir $D/p > $D/prof.out 2>&1; grep -q "posted to the leader" $D/prof.out && ok "the experts were profiled and the profile posted" || { bad "no profile: $(tail -2 $D/prof.out)"; exit 1; }
experts() { curl -s http://$API/status | jget "d['model']['experts']"; }
[ "$(experts)" = 4 ] && ok "4 experts before" || bad "experts before: $(experts)"
$T ctl $API train on --batch 4 --snapshot-every 10 --split-balance 0.1 --split-every 20 > /dev/null 2>&1
for i in $(seq 1 240); do [ "$(experts)" = 5 ] && break; sleep 1; done
[ "$(experts)" = 5 ] && ok "5 experts after: the training split one by itself ($(grep -m1 'splitting expert' $D/n1/trainer.log | cut -c1-90))" || { bad "still $(experts) experts"; tail -5 $D/n1/trainer.log | cut -c1-160; }
for i in $(seq 1 90); do [ "$($T ctl $API health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl $API health)" = green ] && ok "the swarm is green again" || bad "not green after the split"
A=$(curl -s -m 60 http://$API/v1/messages -d '{"max_tokens":8,"temperature":0,"messages":[{"role":"user","content":"The "}]}' | jget "len(d['content'][0]['text'])"); [ "${A:-0}" -gt 0 ] && ok "and it answers ($A characters)" || bad "no answer"
S1=$(grep -c "^step " $D/n1/trainer.log); sleep 15; S2=$(grep -c "^step " $D/n1/trainer.log); [ "$S2" -gt "$S1" ] && ok "training goes on ($S1 -> $S2 log lines)" || bad "training stopped after the split ($S1 -> $S2)"
echo; [ $fail = 0 ] && echo "PASS: an overloaded expert is split by itself" || { echo "FAIL"; exit 1; }
