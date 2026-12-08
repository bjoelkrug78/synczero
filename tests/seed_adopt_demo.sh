#!/bin/bash
# There is ONE swarm (docs/ZERO-CONFIG.md): `synczero seed` on a computer that already holds it ADOPTS it - the fixed ports, the public address and the corpus feed are added to its saved settings, nothing is created (no tokenizer
# is learned, no new swarm ID) - and on a computer that holds none it creates nothing unless the hidden --new is given.
export SYNCZERO_BEACON=off SYNCZERO_NO_UPNP=1 SYNCZERO_NO_HELPERS=1 SYNCZERO_NO_PEERS=1 SYNCZERO_CTL_PORT=${SYNCZERO_CTL_PORT:-17706} SYNCZERO_HTTP_PORT=${SYNCZERO_HTTP_PORT:-17705}
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/synczero_adopt}; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 1; for p in $(pgrep -f "synczero_adopt/"); do [ "$p" != "$$" ] && kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; true; }
trap cleanup EXIT
python3 -c "import pyarrow" 2>/dev/null || { echo "  (pyarrow is not installed: this demo needs it)"; exit 0; }
for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done
rm -rf "$D"; mkdir -p "$D/h"
echo "== a swarm exists in a directory (made the old way, as the owner's Pi has it)"
HOME=$D/h $T node --dir $D/swarm --disk 1G --ram 256M --threads 2 --new --d 32 --heads 2 --layers 2 --ctx 24 --ff 64 --replication 1 > $D/n.log 2>&1 & NP[1]=$!
for i in $(seq 1 60); do [ -s $D/swarm/swarm.id ] && [ -s $D/swarm/api.port ] && break; sleep 1; done; ID=$(cat $D/swarm/swarm.id); kill ${NP[1]}; sleep 4; for p in $(pgrep -f "synczero_adopt/swarm"); do [ "$p" != "$$" ] && kill -9 $p 2>/dev/null; done
[ -n "$ID" ] && ok "swarm ${ID:0:8} is there; no saved settings yet" || { bad "no swarm"; exit 1; }
echo "== synczero seed (no --new) adopts it"
HOME=$D/h $T seed --yes --dir $D/swarm --port 17910 --control-port 17911 --http-port 17912 --advertise 127.0.0.1 > $D/seed.out 2>&1 & NP[2]=$!   # (it goes on to run the node: in the background)
for i in $(seq 1 60); do grep -q "adopted, nothing is created" $D/seed.out && break; sleep 1; done
grep -q "adopted, nothing is created" $D/seed.out && ok "it says so: $(grep -m1 'adopted' $D/seed.out | cut -c1-80)" || bad "not adopted: $(tail -3 $D/seed.out | cut -c1-150)"
sleep 3; kill -9 ${NP[2]} 2>/dev/null; for p in $(pgrep -f "synczero_adopt/swarm"); do [ "$p" != "$$" ] && kill -9 $p 2>/dev/null; done
C=$D/h/.synczero/node.conf; [ -s $C ] && ! grep -qx -- "--new" $C && grep -qx -- "--feed" $C && grep -qx -- "17911" $C && grep -qx -- "127.0.0.1" $C && ok "the saved settings: no --new (a restart can never create a swarm), the fixed ports, the public address, the feed" || bad "conf: $(tr '\n' ' ' < $C 2>/dev/null | cut -c1-300)"
[ "$(cat $D/swarm/swarm.id)" = "$ID" ] && [ ! -e $D/swarm/general.bpe ] && ok "the same swarm ID, no tokenizer was made" || bad "something was created"
grep -qx -- "$D/swarm" $C && ok "the data directory is saved as an absolute path" || bad "dir in conf"
echo "== a computer that holds no swarm: nothing is created without the hidden --new"
HOME=$D/h2 $T seed --yes --dir $D/other > $D/other.out 2>&1; grep -q "only ONE swarm" $D/other.out && [ ! -e $D/other/owner.key ] && ok "it says there is one swarm and creates nothing" || bad "other: $(tail -2 $D/other.out | cut -c1-150)"
echo; [ $fail = 0 ] && echo "PASS: one swarm: an existing seed is adopted, nothing is created without --new" || { echo "FAIL"; exit 1; }
