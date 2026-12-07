#!/bin/bash
# `synczero join ADDRESS`: add a computer to a swarm with no questions and almost no arguments (v0.8.1). A one-node swarm; then a second computer joins with only the leader's address (a leader port is recognised by not being
# a node's), then another with only a NODE's address (it asks that node who leads and takes part directly, because the network is private). What the computer may use comes from the computer (the demo overrides the threads, so
# that a 144-thread machine does not start 72), the settings are saved, and the line that was run is printed.
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47571} SYNCZERO_NO_UPNP=1 SYNCZERO_CTL_PORT=${SYNCZERO_CTL_PORT:-17700} SYNCZERO_HTTP_PORT=${SYNCZERO_HTTP_PORT:-17780}
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/synczero_quickjoin}; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 1; for p in $(ps -eo pid,args | grep "[s]ynczero.* $D/" | awk '{print $1}'); do kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
rm -rf "$D"; mkdir -p "$D/h1" "$D/h2" "$D/h3"
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
alive() { curl -s http://$API/status | jget "sum(1 for x in d['nodes'] if x['state']=='alive')"; }
HOME=$D/h1 $T node --dir $D/n1 --disk 1G --ram 256M --threads 2 --new --d 64 --heads 4 --layers 3 --ctx 32 --ff 256 --replication 2 > $D/n1.log 2>&1 & NP[1]=$!
for i in $(seq 1 60); do [ -s $D/n1/api.port ] && break; sleep 1; done; API=127.0.0.1:$(cat $D/n1/api.port)
for i in $(seq 1 60); do [ "$(alive)" = 1 ] && break; sleep 1; done; [ "$(alive)" = 1 ] && ok "a swarm of one node" || { bad "no first node"; exit 1; }
NODEADDR=$(curl -s http://$API/status | jget "d['nodes'][0]['address']"); APIADDR=127.0.0.1:$SYNCZERO_HTTP_PORT; CTLPORT=$(curl -s http://$API/status | jget "d['master']['control_port']"); LEADER=127.0.0.1:$CTLPORT
echo "== 1) join with only the address the dashboard shows (the leader's API port: the control port is found out)"
HOME=$D/h2 $T join $APIADDR --threads 2 --ram 256M --disk 1G > $D/j2.log 2>&1 & NP[2]=$!
for i in $(seq 1 90); do [ "$(alive)" = 2 ] && break; sleep 1; done
[ "$(alive)" = 2 ] && ok "the second computer is in the swarm (2 nodes alive)" || bad "no second node: $(tail -3 $D/j2.log | cut -c1-150)"
grep -q -- "--master $LEADER" $D/j2.log && ok "it printed the line it ran: $(grep -m1 'synczero node' $D/j2.log | cut -c1-140)" || bad "wrong line: $(grep -m1 'synczero node' $D/j2.log | cut -c1-150)"
grep -q "never uses more" $D/j2.log && grep -q -- "--no-master" $D/j2.log && ok "it says what the computer may use, that it will not lead, and how to change it" || bad "no explanation"
ls $D/h2/.synczero/*.conf $D/h2/.synczero/* 2>/dev/null | grep -q -i "conf\|settings" && ok "the settings were saved in $(ls $D/h2/.synczero | tr '\\n' ' ')" || bad "nothing saved: $(ls -a $D/h2/.synczero 2>&1 | tr '\\n' ' ')"
kill ${NP[2]} 2>/dev/null; for i in $(seq 1 40); do [ "$(alive)" = 1 ] && break; sleep 1; done
echo "== 2) join with only a NODE's address"
HOME=$D/h3 $T join $NODEADDR --threads 2 --ram 256M --disk 1G > $D/j3.log 2>&1 & NP[3]=$!
for i in $(seq 1 90); do [ "$(alive)" = 2 ] && break; sleep 1; done
if grep -q "knows the leader only as 127" $D/j3.log; then ok "(on ONE machine the leader is a loopback address, which a join through a node refuses by design: it needs an address others can reach)"
elif [ "$(alive)" = 2 ]; then ok "the third computer is in the swarm through the node's port"; else bad "no node joined: $(tail -3 $D/j3.log | cut -c1-150)"; fi
grep -q -- "--join $NODEADDR --direct" $D/j3.log && ok "it recognised a node's port: $(grep -m1 'synczero node' $D/j3.log | cut -c1-140)" || bad "wrong line: $(grep -m1 'synczero node' $D/j3.log | cut -c1-150)"
echo "== 3) nothing but the program: it finds the swarm on the network and asks ONE question"
kill ${NP[3]} 2>/dev/null; for i in $(seq 1 40); do [ "$(alive)" = 1 ] && break; sleep 1; done
printf 'y\n' | HOME=$D/h4 $T setup --threads 2 --ram 256M --disk 1G > $D/j4.log 2>&1 & NP[4]=$!
for i in $(seq 1 90); do [ "$(alive)" = 2 ] && break; sleep 1; done
[ "$(alive)" = 2 ] && ok "the computer joined after one answer" || bad "no node joined: $(tail -4 $D/j4.log | cut -c1-160)"
grep -q "Found the swarm" $D/j4.log && ok "it found the swarm by itself: $(grep -m1 'Found the swarm' $D/j4.log | cut -c1-100)" || bad "no discovery: $(head -6 $D/j4.log | cut -c1-120)"
[ "$(grep -c '^How \|^Where may' $D/j4.log)" = 0 ] && ok "none of the long questionnaire was asked" || bad "the questionnaire was asked: $(grep -m2 '^How \|^Where may' $D/j4.log)"
ADDR=$(curl -s http://$API/status | jget "d['master']['address']"); case "$ADDR" in 0.0.0.0*) bad "the leader's address in the status is $ADDR";; *) ok "the leader's address in the status is usable: $ADDR";; esac
echo; [ $fail = 0 ] && echo "PASS: synczero join adds a computer with an address and nothing else" || { echo "FAIL"; exit 1; }
