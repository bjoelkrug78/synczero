#!/bin/bash
# A computer that is simply started (docs/ZERO-CONFIG.md): `synczero` with no arguments and nothing set up asks no questions. It needs to be told once that lending the computer is fine (a terminal: Enter; no terminal: --yes), then
# looks for the swarm - on the local network, then in the seeds (SYNCZERO_SEEDS, ~/.synczero/seeds.txt, the built-in ones, the peers) - and joins it with half of what the computer has; it never creates a swarm; it keeps trying while nobody answers.
export SYNCZERO_BEACON=off SYNCZERO_NO_UPNP=1 SYNCZERO_NO_HELPERS=1 SYNCZERO_CTL_PORT=${SYNCZERO_CTL_PORT:-17716} SYNCZERO_HTTP_PORT=${SYNCZERO_HTTP_PORT:-17715}
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/synczero_autolaunch}; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 1; for p in $(ps -eo pid,args | grep "[s]ynczero.* $D/" | awk '{print $1}'); do kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; true; }
trap cleanup EXIT
for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done
rm -rf "$D"; mkdir -p "$D/seedhome" "$D/home"; jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
HOME=$D/seedhome $T node --dir $D/seed --disk 1G --ram 256M --threads 2 --new --d 64 --heads 4 --layers 2 --ctx 32 --ff 128 --replication 2 --always-on > $D/seed.log 2>&1 & NP[1]=$!
for i in $(seq 1 60); do [ -s $D/seed/api.port ] && break; sleep 1; done; SEEDAPI=127.0.0.1:$(cat $D/seed/api.port)
[ "$(curl -s http://$SEEDAPI/status | jget "d['nodes_alive']")" = 1 ] && ok "a seed is running (API $SEEDAPI)" || { bad "no seed"; exit 1; }
export HOME=$D/home
echo "== no terminal, nothing said: it must not start, and must say why"
SYNCZERO_SEEDS= timeout 20 $T < /dev/null > $D/a.out 2>&1; rc=$?; grep -q "lends part of this computer" $D/a.out && grep -q "Not started" $D/a.out && [ ! -e $D/home/.synczero/consent ] && ok "the notice is shown and nothing is started (exit $rc)" || bad "no notice: $(tail -3 $D/a.out)"
echo "== nobody answers: it keeps looking, and does not create a swarm"
SYNCZERO_SEEDS= timeout 14 $T --yes < /dev/null > $D/b.out 2>&1; grep -q "no swarm reachable yet" $D/b.out && ! grep -q "creating it" $D/b.out && ok "it waits and tries again: $(grep -m1 'reachable yet' $D/b.out | cut -c1-110)" || bad "no waiting: $(tail -3 $D/b.out)"
[ -e $D/home/.synczero/consent ] && ok "the consent is remembered" || bad "no consent file"
echo "== a seed answers: no questions, half of the computer, the swarm has two nodes"
SYNCZERO_SEEDS=$SEEDAPI $T < /dev/null > $D/c.out 2>&1 & NP[2]=$!
for i in $(seq 1 90); do [ "$(curl -s http://$SEEDAPI/status | jget "d['nodes_alive']")" = 2 ] && break; sleep 1; done
[ "$(curl -s http://$SEEDAPI/status | jget "d['nodes_alive']")" = 2 ] && ok "this computer joined by itself: 2 nodes alive" || bad "no join: $(tail -4 $D/c.out | cut -c1-160)"
grep -q "A seed answers" $D/c.out && ok "$(grep -m1 'A seed answers' $D/c.out)" || bad "the seed was not named"
[ -s $D/home/.synczero/node.conf ] && ok "the settings are saved ($(grep -c . $D/home/.synczero/node.conf) lines): the next plain start needs nothing" || bad "no node.conf"
echo "== seeds: the list and the owner's own"
$T seeds > $D/s.out 2>&1; grep -q "10.0.0.200" $D/s.out && grep -q "76.103.39.114:7100" $D/s.out && ok "synczero seeds lists the Pi and its public address" || bad "seeds: $(cat $D/s.out | head -5)"
$T seeds add seed.example.org:7100 > /dev/null; $T seeds | grep -q "seed.example.org:7100" && ok "seeds add" || bad "seeds add"; $T seeds remove seed.example.org:7100 > /dev/null
echo; [ $fail = 0 ] && echo "PASS: a plain start joins the swarm by itself" || { echo "FAIL"; exit 1; }
