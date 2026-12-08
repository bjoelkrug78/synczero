#!/bin/bash
# One ID per node, and what the leader has seen of it (docs/ZERO-CONFIG.md): a node that is started for the first time gets a new random ID; a restart on the same machine (same data directory) is the same ID; another machine another ID.
# The leader keeps a ledger by ID - when it first appeared, how often it came back, how much of the last day and week it was online, how long its requests to the peers take - in <dir>/ledger.json: it survives the node's
# restarts and the leader's own (`synczero ctl nodes` shows it, /nodes/ledger has it as JSON, the dashboard has a column).
export SYNCZERO_BEACON=off SYNCZERO_NO_UPNP=1 SYNCZERO_NO_HELPERS=1 SYNCZERO_NO_PEERS=1 SYNCZERO_CTL_PORT=${SYNCZERO_CTL_PORT:-17726} SYNCZERO_HTTP_PORT=${SYNCZERO_HTTP_PORT:-17725}
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/synczero_nodeid}; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 1; for p in $(pgrep -f "synczero_nodeid/"); do [ "$p" != "$$" ] && kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; true; }
trap cleanup EXIT
for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done
rm -rf "$D"; mkdir -p "$D/hs" "$D/hb" "$D/hc"; jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
seed() { HOME=$D/hs $T node --dir $D/seed --disk 1G --ram 256M --threads 2 --new --d 32 --heads 2 --layers 2 --ctx 24 --ff 64 --replication 1 --always-on > $D/seed$1.log 2>&1 & }
seed 1; NP[1]=$!
for i in $(seq 1 60); do [ -s $D/seed/api.port ] && break; sleep 1; done; API=127.0.0.1:$(cat $D/seed/api.port)
join() { HOME=$1 $T join $API --yes --dir $1/node < /dev/null > $1/out.log 2>&1 & }
alive() { curl -s -m 3 http://$API/status | jget "d['nodes_alive']"; }
echo "== a new node gets a new random ID, and keeps it"
join $D/hb; NP[2]=$!; for i in $(seq 1 90); do [ -s $D/hb/node/worker.id ] && [ "$(alive)" = 2 ] && break; sleep 1; done
IDB=$(cat $D/hb/node/worker.id); [ ${#IDB} = 32 ] && ok "node B has a random 128-bit ID: ${IDB:0:12}..." || bad "no ID for B: '$IDB'"
join $D/hc; NP[3]=$!; for i in $(seq 1 90); do [ -s $D/hc/node/worker.id ] && [ "$(alive)" = 3 ] && break; sleep 1; done
IDC=$(cat $D/hc/node/worker.id); [ -n "$IDC" ] && [ "$IDC" != "$IDB" ] && ok "node C is another machine: another ID (${IDC:0:12}...)" || bad "C has B's ID"
sleep 15; N=$($T ctl $API nodes | grep -c "alive"); [ "$N" = 3 ] && ok "the ledger lists 3 nodes alive: $($T ctl $API nodes | sed -n 2p | cut -c1-110)" || bad "ledger: $($T ctl $API nodes | head -6)"
FS0=$(curl -s http://$API/nodes/ledger | jget "[n['first_seen'] for n in d['nodes'] if n['id']=='$IDB'][0]")
echo "== node B stops and comes back: the same ID, a second session"
kill -INT ${NP[2]}; for i in $(seq 1 40); do [ "$(alive)" = 2 ] && break; sleep 1; done; sleep 6
join $D/hb; NP[2]=$!; for i in $(seq 1 90); do [ "$(alive)" = 3 ] && break; sleep 1; done; sleep 8
[ "$(cat $D/hb/node/worker.id)" = "$IDB" ] && ok "the same ID after the restart" || bad "B got another ID"
[ "$(curl -s http://$API/nodes/ledger | jget "[n['sessions'] for n in d['nodes'] if n['id']=='$IDB'][0]")" = 2 ] && ok "the ledger counts two sessions for it" || bad "sessions: $(curl -s http://$API/nodes/ledger | jget "[(n['label'],n['sessions']) for n in d['nodes']]")"
[ "$(curl -s http://$API/nodes/ledger | jget "[n['first_seen'] for n in d['nodes'] if n['id']=='$IDB'][0]")" = "$FS0" ] && ok "and still knows when it first appeared" || bad "first seen changed"
A=$(curl -s http://$API/nodes/ledger | jget "[n['availability_24h'] for n in d['nodes'] if n['id']=='$IDB'][0]"); python3 -I -c "import sys; sys.exit(0 if 0.5 < $A <= 1 else 1)" && ok "it was online $(python3 -I -c "print(round(100*$A))")% of its time" || bad "availability $A"
echo "== the leader restarts: the ledger is still there"
sleep 62; [ -s $D/seed/master-state/ledger.json ] && ok "<dir>/master-state/ledger.json is written" || bad "no ledger.json"
for p in $(pgrep -f "synczero_nodeid/seed"); do [ "$p" != "$$" ] && kill -9 $p 2>/dev/null; done; sleep 2; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D/seed"*) rm -rf "$d";; esac; done; rm -f $D/seed/api.port
seed 2; NP[4]=$!
for i in $(seq 1 300); do [ -s $D/seed/api.port ] && [ "$(curl -s -m 3 http://127.0.0.1:$(cat $D/seed/api.port)/nodes/ledger | jget "len(d['nodes'])")" -ge 3 ] 2>/dev/null && break; sleep 1; done; API=127.0.0.1:$(cat $D/seed/api.port)
[ "$(curl -s -m 3 http://$API/nodes/ledger | jget "[n['first_seen'] for n in d['nodes'] if n['id']=='$IDB'][0]")" = "$FS0" ] && ok "the new leader knows B's history: first seen unchanged" || bad "history lost: $(curl -s -m 3 http://$API/nodes/ledger | head -c 200)"
echo; [ $fail = 0 ] && echo "PASS: every node has one ID, and the leader keeps its history" || { echo "FAIL"; exit 1; }
