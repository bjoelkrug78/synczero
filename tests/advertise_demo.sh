#!/bin/bash
# A node that advertises its PUBLIC address must still talk to itself (docs/ZERO-CONFIG.md): many home routers do not carry a connection from inside back to their own public address, so the trainer, the browser door and the corpus
# feed of a seed that says `--advertise 76.103.39.114` would fail to reach their own leader. Here the advertised address is one that nobody answers (203.0.113.7, a documentation address): the node reaches itself directly
# (SYNCZERO_SELF_ADDR), so the swarm trains by itself and the browser door answers. And the dashboard page is public (read-only), the chat box and the heavier endpoints are not.
HERE=$(cd "$(dirname "$0")/.." && pwd); cd $HERE
export SYNCZERO_BEACON=off SYNCZERO_NO_UPNP=1 SYNCZERO_NO_PEERS=1 SYNCZERO_CTL_PORT=${SYNCZERO_CTL_PORT:-17286} SYNCZERO_HTTP_PORT=${SYNCZERO_HTTP_PORT:-17285}; unset SYNCZERO_NO_HELPERS
T=${T:-$HERE/build/synczero}; D=${D:-/tmp/synczero_advertise}; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 1; for p in $(pgrep -f "synczero_advertise/"); do [ "$p" != "$$" ] && kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; true; }
trap cleanup EXIT
for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done
rm -rf "$D"; mkdir -p "$D/home" "$D/bin"; export HOME=$D/home; cp "$T" $D/bin/synczero; cp -r $HERE/web $D/bin/web; T=$D/bin/synczero
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
cat $HERE/src/model.hpp $HERE/src/master.hpp | head -c 120000 > $D/corpus.txt
$T node --dir $D/n1 --disk 1G --ram 256M --threads 2 --new --d 32 --heads 2 --layers 2 --ctx 24 --ff 64 --replication 1 --always-on --advertise 203.0.113.7 --port 17280 --control-port $SYNCZERO_CTL_PORT --http-port $SYNCZERO_HTTP_PORT --helper-port 17287 > $D/n1.log 2>&1 & NP[1]=$!
for i in $(seq 1 90); do curl -s -m 2 http://127.0.0.1:$SYNCZERO_HTTP_PORT/status | grep -q '"nodes_alive"' && break; sleep 1; done
[ "$(curl -s -m 3 http://127.0.0.1:$SYNCZERO_HTTP_PORT/status | jget "d['nodes_alive']")" = 1 ] && ok "the node is alive, advertising 203.0.113.7 (an address nobody answers)" || { bad "no node: $(tail -3 $D/n1.log | cut -c1-150)"; exit 1; }
export SYNCZERO_OWNER_KEY=$D/n1/owner.key; $T data add $D/corpus.txt --chunk 16K --master 127.0.0.1:$SYNCZERO_HTTP_PORT > /dev/null 2>&1
for i in $(seq 1 120); do grep -q "started the trainer" $D/n1.log && break; sleep 1; done
grep -q "started the trainer" $D/n1.log && ok "the swarm trains by itself: $(grep -m1 'started the trainer' $D/n1.log | cut -c1-100)" || bad "no trainer started: $(grep 'waiting' $D/n1.log | tail -1 | cut -c1-160)"
for i in $(seq 1 60); do grep -q "^step " $D/n1/trainer.log 2>/dev/null && break; sleep 1; done
grep -q "^step " $D/n1/trainer.log && ok "and it trains: $(grep '^step ' $D/n1/trainer.log | tail -1 | cut -c1-70)" || bad "the trainer does not train: $(tail -3 $D/n1/trainer.log | cut -c1-150)"
grep -q "the swarm's trainer has ended" $D/n1.log && bad "the trainer ended: $(grep 'trainer has ended' $D/n1.log | head -1 | cut -c1-120)" || ok "it has not ended"
for i in $(seq 1 60); do curl -s -m 2 http://127.0.0.1:17287/h/stats | grep -q helpers_now && break; sleep 1; done
curl -s -m 3 http://127.0.0.1:17287/h/stats | grep -q helpers_now && ok "the browser door answers" || bad "no browser door: $(tail -3 $D/n1/helperdoor.log 2>/dev/null | cut -c1-150)"
grep -q "the browser-helper door has ended" $D/n1.log && bad "the door ended" || ok "the door has not ended"
echo; [ $fail = 0 ] && echo "PASS: a node that advertises its public address still reaches itself" || { echo "FAIL"; exit 1; }
