#!/bin/bash
# A seed never starts a second swarm (docs/ZERO-CONFIG.md): `synczero seed` looks for a swarm on the network FIRST - before it fetches any text - and says so and stops if one announces itself; and a seed whose own directory holds a swarm
# continues that one (it leads it again) instead of creating a new one.
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47516} SYNCZERO_CTL_PORT=${SYNCZERO_CTL_PORT:-17716} SYNCZERO_HTTP_PORT=${SYNCZERO_HTTP_PORT:-17715} SYNCZERO_NO_UPNP=1 SYNCZERO_NO_HELPERS=1
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/synczero_seedguard}; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 1; for p in $(pgrep -f "synczero_seedguard/"); do [ "$p" != "$$" ] && kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; true; }
trap cleanup EXIT
for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done
rm -rf "$D"; mkdir -p "$D/h1" "$D/h2"
HOME=$D/h1 $T node --dir $D/a --disk 1G --ram 256M --threads 2 --new --d 32 --heads 2 --layers 2 --ctx 24 --ff 64 --replication 1 > $D/a.log 2>&1 & NP[1]=$!
for i in $(seq 1 60); do [ -s $D/a/api.port ] && break; sleep 1; done; sleep 4
echo "== another computer runs synczero seed while a swarm is there"
HOME=$D/h2 timeout 60 $T seed --yes --new --dir $D/b > $D/b.out 2>&1; rc=$?
grep -q "already announces itself" $D/b.out && ok "it says so and stops (exit $rc): $(grep -m1 'already announces' $D/b.out | cut -c1-120)" || bad "no refusal: $(tail -3 $D/b.out | cut -c1-150)"
[ ! -e $D/b/general.bpe ] && [ ! -d $D/h2/.synczero/seedwork ] && ok "nothing was fetched or created" || bad "it started to fetch"
echo "== without the hidden --new a seed creates nothing"
HOME=$D/h2 timeout 30 $T seed --yes --dir $D/c > $D/c.out 2>&1; grep -q "only ONE swarm" $D/c.out && [ ! -e $D/c/general.bpe ] && ok "no --new: it says there is one swarm, and creates nothing" || bad "created something: $(tail -2 $D/c.out | cut -c1-140)"
echo "== the seed's own directory holds the swarm: it leads it again, no second swarm"
kill -9 ${NP[1]} $(pgrep -f "synczero_seedguard/a") 2>/dev/null; sleep 2; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; ID=$(cat $D/a/swarm.id); rm -f $D/a/api.port
HOME=$D/h1 $T node --dir $D/a --disk 1G --ram 256M --threads 2 --new --d 32 --heads 2 --layers 2 --ctx 24 --ff 64 --replication 1 > $D/a2.log 2>&1 & NP[2]=$!
for i in $(seq 1 240); do grep -q "term 2" $D/a2.log && break; sleep 1; done
[ "$(cat $D/a/swarm.id)" = "$ID" ] && grep -q "it will lead it again" $D/a2.log && ok "the same swarm (${ID:0:8}) is led again: $(grep -m1 'lead it again' $D/a2.log | cut -c1-90)" || bad "not the same swarm: $(tail -3 $D/a2.log | cut -c1-140)"
echo; [ $fail = 0 ] && echo "PASS: a seed never starts a second swarm" || { echo "FAIL"; exit 1; }
