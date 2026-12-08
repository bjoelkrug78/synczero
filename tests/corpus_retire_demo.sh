#!/bin/bash
# The rolling corpus (docs/ZERO-CONFIG.md): the corpus has a limit (`ctl corpus limit SIZE|auto|off`). The trainer reports which chunks it samples; over the limit, the OLDEST chunks that the training has used enough (`ctl corpus retire-after
# EPOCHS`: sampled that many times their size) are taken out of the corpus and the nodes drop their copies; chunks that were not used are never retired; the training goes on with what is left.
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47496} SYNCZERO_CTL_PORT=${SYNCZERO_CTL_PORT:-17696} SYNCZERO_HTTP_PORT=${SYNCZERO_HTTP_PORT:-17695} SYNCZERO_NO_UPNP=1 SYNCZERO_NO_HELPERS=1 SYNCZERO_DATA_ORPHAN_S=6
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/synczero_retire}; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 1; for p in $(pgrep -f "synczero_retire/"); do [ "$p" != "$$" ] && kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; true; }
trap cleanup EXIT
for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done
rm -rf "$D"; mkdir -p "$D/home"; export HOME=$D/home; cat $HERE/src/model.hpp $HERE/src/master.hpp $HERE/src/net.hpp $HERE/src/worker.hpp | head -c 130000 > $D/corpus.txt
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
$T node --dir $D/n1 --disk 1G --ram 256M --threads 2 --new --d 32 --heads 2 --layers 2 --ctx 24 --ff 64 --replication 2 > $D/n1.log 2>&1 & NP[1]=$!
for i in $(seq 1 60); do [ -s $D/n1/api.port ] && break; sleep 1; done; API=127.0.0.1:$(cat $D/n1/api.port); export SYNCZERO_OWNER_KEY=$D/n1/owner.key
$T node --dir $D/n2 --disk 1G --ram 256M --threads 2 > $D/n2.log 2>&1 & NP[2]=$!
for i in $(seq 1 90); do [ "$($T ctl $API health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl $API health)" = green ] && ok "two nodes, green" || { bad "not green"; exit 1; }
$T ctl $API train off > /dev/null 2>&1; $T data add $D/corpus.txt --chunk 8K --master $API > /dev/null 2>&1
st() { curl -s http://$API/status; }; N0=$(st | jget "d['data']['shards']"); B0=$(st | jget "d['data']['bytes']"); ok "$N0 chunks, $B0 bytes in the corpus: $($T ctl $API corpus | cut -c1-150)"
echo "== over the limit, but nothing has been used: nothing is retired"
$T ctl $API corpus limit 60K > /dev/null; $T ctl $API corpus now > /dev/null; sleep 2; [ "$(st | jget "d['data']['shards']")" = "$N0" ] && ok "all $N0 chunks stay (the training has not sampled any)" || bad "chunks were retired that nobody used"
echo "== the training samples the corpus, then the oldest used chunks make room"
$T dtrain --master $API --batch 8 --lr 3e-3 --steps 120 --log-every 40 --no-grow > $D/train.out 2>&1; sleep 3
U=$(st | jget "d['data']['corpus']['used_epochs']"); python3 -I -c "import sys; sys.exit(0 if $U > 0.05 else 1)" && ok "the training has sampled $U times the size of the corpus" || bad "no usage reported: $U"
$T ctl $API corpus retire-after 0.03 > /dev/null; $T ctl $API corpus now > /dev/null; sleep 2
N1=$(st | jget "d['data']['shards']"); B1=$(st | jget "d['data']['bytes']"); R=$(st | jget "d['data']['corpus']['retired_chunks']")
[ "$N1" -lt "$N0" ] && [ "$R" -ge 1 ] && python3 -I -c "import sys; sys.exit(0 if $B1 <= 60000 else 1)" && ok "$R chunks retired: $N0 -> $N1 chunks, $B0 -> $B1 bytes (the limit is 60K)" || bad "chunks $N0 -> $N1, bytes $B0 -> $B1, retired $R"
FIRST=$(curl -s http://$API/data/manifest | jget "d['shards'][0][0]"); [ "$FIRST" != "d000000" ] && ok "the oldest ones went (the corpus now starts at $FIRST)" || bad "the oldest chunk is still there"
echo "== the nodes drop what was retired"
F0=$(ls $D/n1/data 2>/dev/null | grep -c "^d"); for i in $(seq 1 40); do F1=$(ls $D/n1/data 2>/dev/null | grep -c "^d"); [ "$F1" -le "$N1" ] && break; sleep 2; done
[ "$F1" -le "$N1" ] && ok "node 1 holds $F1 chunk files now (it held $F0)" || bad "node 1 still holds $F1 chunk files for a corpus of $N1"
echo "== the training goes on with what is left"
$T dtrain --master $API --batch 8 --lr 3e-3 --steps 160 --log-every 40 --no-grow > $D/train2.out 2>&1; rc=$?; grep -q "^step *160 " $D/train2.out && ok "20... 160 steps trained on the remaining corpus (exit $rc)" || bad "training failed: $(tail -3 $D/train2.out | cut -c1-150)"
echo "== a limit of off or auto"
$T ctl $API corpus limit off | grep -q "limit none (off)" && ok "limit off: no limit" || bad "limit off: $($T ctl $API corpus | cut -c1-120)"; $T ctl $API corpus limit auto | grep -q "(auto)" && ok "limit auto" || bad "limit auto"
echo; [ $fail = 0 ] && echo "PASS: the corpus stays within its limit; used chunks make room, unused ones never" || { echo "FAIL"; exit 1; }
