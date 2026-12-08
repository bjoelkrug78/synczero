#!/bin/bash
# The browser helper by itself (docs/BROWSER-HELPER.md): the seed (the node with the owner's key) keeps the helper page open; the swarm trains by itself; when a BROWSER (headless Firefox) opens the page,
# the swarm's own training steps aside and the browser's updates are applied by the shard holders; when the browser is gone the swarm's own training goes on. Needs firefox (skipped without).
unset SYNCZERO_NO_HELPERS; export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47599} SYNCZERO_CTL_PORT=${SYNCZERO_CTL_PORT:-17799} SYNCZERO_HTTP_PORT=${SYNCZERO_HTTP_PORT:-17798} SYNCZERO_NO_UPNP=1 SYNCZERO_NO_INT8=1 SYNCZERO_HELPER_IDLE_S=25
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
echo "== a browser comes"
mkdir -p $D/ff; (timeout 150 firefox --headless --profile $D/ff "http://127.0.0.1:$HP/helper?auto=1" > /dev/null 2>&1 &); FF=$!
for i in $(seq 1 90); do grep -q "steps aside" $D/n1.log && break; sleep 1; done
grep -q "steps aside" $D/n1.log && ok "the swarm's own training stepped aside" || bad "the training did not step aside"
for i in $(seq 1 90); do [ "$(grep -c 'arrival' $D/n1/helperdoor/islands.log 2>/dev/null)" -ge 3 ] && break; sleep 1; done
NA=$(grep -c 'arrival' $D/n1/helperdoor/islands.log 2>/dev/null); [ "${NA:-0}" -ge 3 ] && ok "$NA arrivals from the browser were applied by the holders: $(grep 'arrival' $D/n1/helperdoor/islands.log | tail -1 | cut -c1-130)" || bad "no arrivals (log: $(tail -3 $D/n1/helperdoor.log | cut -c1-150))"
curl -s http://127.0.0.1:$HP/h/stats | cut -c1-160 | sed 's/^/  stats: /'
echo "== the browser goes"
pkill -9 -f "profile $D/ff"; sleep 1
for i in $(seq 1 200); do grep -q "no browser helper any more" $D/n1.log && break; sleep 1; done
grep -q "no browser helper any more" $D/n1.log && ok "the swarm's own training goes on" || bad "the training did not come back: $(tail -3 $D/n1.log | cut -c1-150)"
for i in $(seq 1 60); do [ "$(grep -c 'started the trainer' $D/n1.log)" -ge 2 ] && break; sleep 1; done
[ "$(grep -c 'started the trainer' $D/n1.log)" -ge 2 ] && ok "the normal trainer started again" || bad "no second trainer start"
$T pull $D/after --master $API > $D/pull.log 2>&1 && ok "a consistent model afterwards" || bad "inconsistent pull: $(tail -2 $D/pull.log)"
echo; [ $fail = 0 ] && echo "PASS: the browser helper switches the swarm's training by itself" || { echo "FAIL"; exit 1; }
