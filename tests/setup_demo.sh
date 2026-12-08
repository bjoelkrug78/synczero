#!/bin/bash
# `synczero` with no arguments is a node (src: interactive_setup in tools/main.cpp): the program explains what a node is, asks what this machine may give - disk, memory, CPU threads: always
# explicit - finds the swarm on the network (or asks where it is, or offers to create one), saves the answers and starts the node; next time `synczero` alone starts the same node without asking.
# Checked, with the answers piped in (a person types them): 0) the swarm exists (the questionnaire cannot create one: there is ONE swarm); 1) a second computer finds it and joins: bad answers are asked again, the node starts with
# exactly what was said, the settings are saved; 3) after a stop, `synczero` alone starts that node again from the saved settings, without a question; 4) with no settings and no terminal it does not hang.
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47328}   # a private beacon port: never mix with a real swarm on this network
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_setup}; fail=0
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D/home1" "$D/home2" "$D/home3"
PIDS=""
cleanup() { kill $PIDS 2>/dev/null; for p in $(ps -eo pid,args | grep -E "synczero.*$D" | grep -v grep | awk '{print $1}'); do kill $p 2>/dev/null; done; sleep 1; pkill -9 -f "[s]ynczero (node|master|dtrain) .*$D" 2>/dev/null; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
status() { curl -s -m 5 http://127.0.0.1:$(cat $D/$1/api.port)/status; }
wait_for() { local n=$1; shift; for i in $(seq 1 $n); do "$@" 2>/dev/null && return 0; sleep 1; done; return 1; }
alive() { [ "$(status $1 | jget "d['nodes_alive']")" = "$2" ]; }

echo "== 0) the swarm exists (made the recovery way: there is ONE swarm and the questionnaire cannot create another)"
HOME=$D/home1 $T node --dir $D/n1 --disk 1G --ram 256M --threads 2 --new --d 64 --heads 4 --layers 3 --ctx 32 --ff 256 --replication 2 --always-on > $D/seed.log 2>&1 & P1=$!; PIDS="$PIDS $P1"
wait_for 120 test -s $D/n1/api.port && wait_for 60 alive n1 1 && ok "the first node is alive (width 64, 3 layers)" || bad "no first node: $(tail -3 $D/seed.log | tr '\n' '|' | cut -c1-200)"
[ -f $D/n1/owner.key ] && ok "with the owner key in its directory" || bad "no owner key"

echo; echo "== 1) a second computer: bad answers are asked again; it finds the swarm and joins it; no way to create one"
cat > $D/answers2.txt <<ANS
n
$D/n2
lots
1G
256M
0
2
n
y
Berlin
y
y
ANS
HOME=$D/home2 $T setup < $D/answers2.txt > $D/setup2.log 2>&1 & P2=$!; PIDS="$PIDS $P2"
wait_for 120 test -s $D/n2/api.port && wait_for 90 alive n1 2 && ok "node 2 joined: 2 nodes alive" || bad "node 2 did not join: $(tail -5 $D/setup2.log | tr '\n' '|' | cut -c1-300)"
grep -q "Found the swarm" $D/setup2.log && ok "it found the swarm by itself: '$(grep -m1 'Found the swarm' $D/setup2.log | cut -c1-90)'" || bad "no 'Found the swarm'"
grep -q "'lots' is not a size for the disk" $D/setup2.log && ok "'lots' as a disk size was asked again" || bad "no re-prompt for a bad size"
grep -q "a number of threads, at least 1" $D/setup2.log && ok "0 threads was asked again" || bad "no re-prompt for 0 threads"
grep -q "create a NEW swarm" $D/setup2.log && bad "the questionnaire offered to create a swarm" || ok "it never offered to create a swarm (only ONE swarm)"
CONF=$D/home2/.synczero/node.conf; [ -f $CONF ] && ok "the settings are saved: $(grep -v '^#' $CONF | tr '\n' ' ' | cut -c1-200)" || bad "no $CONF"
grep -qx -- "--disk" $CONF && grep -qx "1G" $CONF && grep -qx "256M" $CONF && grep -qx -- "--threads" $CONF && grep -qx "2" $CONF && ! grep -qx -- "--new" $CONF && ok "with exactly the answers (1G disk, 256M memory, 2 threads), and no --new" || bad "wrong settings in $CONF"
grep -qx -- "--location" $CONF && grep -qx "52.52,13.40,Berlin" $CONF && ok "the place was asked for, and 'Berlin' became 52.52,13.40,Berlin in the saved settings" || bad "no --location in $CONF"
[ "$(status n1 | jget "[x['place'] for x in d['nodes'] if x['place']] ")" = "['Berlin']" ] && ok "and the node tells the swarm: Berlin" || bad "place in /status: $(status n1 | jget "[x['place'] for x in d['nodes']]")"

echo; echo "== 3) after a stop, synczero alone starts the second node again without a question"
kill $P2 2>/dev/null
for i in $(seq 1 40); do [ "$(ps -eo args | grep -E "synczero (node|worker) .*$D/n2" | grep -v grep | wc -l)" = 0 ] && break; sleep 1; done
wait_for 40 alive n1 1; rm -f $D/n2/api.port
HOME=$D/home2 $T < /dev/null > $D/start3.log 2>&1 & P3=$!; PIDS="$PIDS $P3"
wait_for 90 test -s $D/n2/api.port && wait_for 90 alive n1 2 && ok "started again from the saved settings, and joined: 2 nodes alive" || bad "no restart: $(tail -3 $D/start3.log | tr '\n' '|' | cut -c1-250)"
grep -q "^Starting your node with the settings you chose on" $D/start3.log && ok "it said what it does: '$(grep -m1 'Starting your node' $D/start3.log | cut -c1-110)'" || bad "no 'Starting your node' line"
grep -q "Where may the node keep" $D/start3.log && bad "it asked questions although the settings were saved" || ok "and asked nothing"
[ "$(status n1 | jget "d['config']['d']")" = 64 ] && ok "it is the same swarm, with its model (width 64)" || bad "not the same swarm"

echo; echo "== 4) nothing saved and no terminal: it does not hang (it shows the notice and does not start until it is told that this is fine)"
OUT=$(HOME=$D/home3 timeout 20 $T < /dev/null 2>&1); RC=$?
[ $RC = 1 ] && echo "$OUT" | grep -q "lends part of this computer" && echo "$OUT" | grep -q "Not started" && ok "exit code 1, the notice, and 'Not started: there is no terminal to ask in'" || bad "rc $RC '$OUT'"
[ $fail = 0 ] && echo "PASS: synczero with no arguments asks what this machine may give and starts a node" || { echo "FAIL"; exit 1; }
