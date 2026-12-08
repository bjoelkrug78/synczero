#!/bin/bash
# SEVERAL browser helpers (headless Firefox, K of them) at once: their updates are combined into one outer step per round (batching), and the network trains faster the more of them there are. Measured: tokens per second
# applied to the swarm with 1 helper, then with K. (Compare helper_auto_demo.sh: one browser, the hand-over of the training.)
# The browser helper by itself (docs/BROWSER-HELPER.md): the seed (the node with the owner's key) keeps the helper page open; the swarm trains by itself; when a BROWSER (headless Firefox) opens the page,
# the swarm's own training steps aside and the browser's updates are applied by the shard holders; when the browser is gone the swarm's own training goes on. Needs firefox (skipped without).
unset SYNCZERO_NO_HELPERS; export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47599} SYNCZERO_CTL_PORT=${SYNCZERO_CTL_PORT:-17799} SYNCZERO_HTTP_PORT=${SYNCZERO_HTTP_PORT:-17798} SYNCZERO_NO_UPNP=1 SYNCZERO_NO_INT8=1 SYNCZERO_HELPER_IDLE_S=25 K=${K:-4} SECS=${SECS:-8}
HP=${HP:-17797}; HERE=$(cd "$(dirname "$0")/.." && pwd); D=${D:-/tmp/synczero_helper_auto}; fail=0; NP=(); FF=""
command -v firefox > /dev/null || { echo "SKIP: no firefox"; exit 0; }
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
cleanup() { kill $FF ${NP[@]} 2>/dev/null; sleep 1; for p in $(ps -eo pid,args | grep "[s]ynczero.* $D/" | awk '{print $1}'); do kill -9 $p 2>/dev/null; done; pkill -9 -f "profile $D/ff" 2>/dev/null; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; true; }
trap cleanup EXIT
for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done   # (the RAM state of an earlier, killed run of this demo)
rm -rf "$D"; mkdir -p "$D/home" "$D/bin"; export HOME=$D/home; cp "${T:-$HERE/build/synczero}" $D/bin/synczero; cp -r $HERE/web $D/bin/web; T=$D/bin/synczero
cat $HERE/src/model.hpp $HERE/src/master.hpp $HERE/src/net.hpp > $D/corpus.txt
$T node --dir $D/n1 --disk 1G --ram 256M --threads 2 --new --d 64 --heads 4 --layers 3 --ctx 32 --ff 256 --replication 2 --helper-port $HP > $D/n1.log 2>&1 & NP[1]=$!
for i in $(seq 1 60); do [ -s $D/n1/api.port ] && break; sleep 1; done; API=127.0.0.1:$(cat $D/n1/api.port); export SYNCZERO_OWNER_KEY=$D/n1/owner.key
$T node --dir $D/n2 --disk 1G --ram 256M --threads 2 > $D/n2.log 2>&1 & NP[2]=$!
for i in $(seq 1 90); do [ "$($T ctl $API health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl $API health)" = green ] && ok "a swarm of two nodes, green" || { bad "not green"; exit 1; }
$T data add $D/corpus.txt --master $API > /dev/null 2>&1; $T ctl $API train on --batch 4 --no-grow > /dev/null 2>&1
for i in $(seq 1 90); do grep -q "started the trainer" $D/n1.log && break; sleep 1; done
grep -q "started the trainer" $D/n1.log && ok "the swarm trains by itself" || { bad "no training: $(tail -3 $D/n1.log | cut -c1-150)"; exit 1; }
grep -q "browser helpers are welcome" $D/n1.log && ok "the seed keeps the helper page open: $(grep -m1 'welcome' $D/n1.log | cut -c1-140)" || bad "no helper door announced"
for i in $(seq 1 60); do [ "$(curl -s -o /dev/null -w %{http_code} http://127.0.0.1:$HP/helper)" = 200 ] && break; sleep 1; done
[ "$(curl -s -o /dev/null -w %{http_code} http://127.0.0.1:$HP/helper)" = 200 ] && ok "the page is served" || bad "no page"
tok() { curl -s http://127.0.0.1:$HP/h/stats | python3 -I -c "import sys,json; print(int(json.load(sys.stdin)['tokens']))"; }
start_ff() { mkdir -p $D/ff$1; (timeout 400 firefox --headless --profile $D/ff$1 "http://127.0.0.1:$HP/helper?auto=1&seconds=$SECS" > /dev/null 2>&1 &); }
echo "== one browser"
start_ff 1; for i in $(seq 1 90); do [ "$(tok)" -gt 0 ] && break; sleep 1; done; sleep 15
A0=$(tok); sleep 60; A1=$(tok); R1=$(( (A1 - A0) / 60 )); ok "1 helper: $R1 tokens per second applied to the swarm"
echo "== $K browsers"
for k in $(seq 2 $K); do start_ff $k; done; sleep 30
B0=$(tok); sleep 60; B1=$(tok); RK=$(( (B1 - B0) / 60 )); ok "$K helpers: $RK tokens per second applied to the swarm"
python3 -I -c "import sys; sys.exit(0 if $RK > 1.5 * $R1 else 1)" && ok "the network is $(python3 -I -c "print(round($RK/max(1,$R1),2))")x faster with $K helpers" || bad "no speedup: $R1 -> $RK tokens/s"
grep "batch of" $D/n1/helperdoor/islands.log | tail -3 | cut -c1-140 | sed 's/^/  /'
curl -s http://127.0.0.1:$HP/h/stats | python3 -I -c "import sys,json; l=json.load(sys.stdin)['loss']; print('  loss of the helpers: first', l[:3], 'last', l[-3:])"
$T pull $D/after --master $API > $D/pull.log 2>&1 && ok "a consistent model afterwards" || bad "inconsistent pull: $(tail -2 $D/pull.log)"
echo; [ $fail = 0 ] && echo "PASS: several browser helpers train together and faster" || { echo "FAIL"; exit 1; }
