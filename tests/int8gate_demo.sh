#!/bin/bash
# The int8 quality gate (docs/DAYNIGHT.md): with the gate on, an int8 copy is served only after `synczero int8 gate` measured it against its float32 original and approved it. A rejection (an impossible limit) keeps float32 serving; an
# approval lets the complete int8 copy serve; `ctl int8gate` and /status say what was measured.
unset SYNCZERO_NO_INT8; export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47566} SYNCZERO_CTL_PORT=${SYNCZERO_CTL_PORT:-17766} SYNCZERO_HTTP_PORT=${SYNCZERO_HTTP_PORT:-17765} SYNCZERO_NO_UPNP=1 SYNCZERO_NO_HELPERS=1
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/synczero_int8gate}; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 1; for p in $(ps -eo pid,args | grep "[s]ynczero.* $D/" | awk '{print $1}'); do kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; true; }
trap cleanup EXIT
for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done
rm -rf "$D"; mkdir -p "$D/home"; export HOME=$D/home; cat $HERE/src/model.hpp $HERE/src/master.hpp $HERE/src/net.hpp > $D/corpus.txt
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
$T node --dir $D/n1 --disk 1G --ram 256M --threads 2 --new --d 64 --heads 4 --layers 2 --ctx 32 --ff 128 --replication 2 > $D/n1.log 2>&1 & NP[1]=$!
for i in $(seq 1 60); do [ -s $D/n1/api.port ] && break; sleep 1; done; API=127.0.0.1:$(cat $D/n1/api.port); export SYNCZERO_OWNER_KEY=$D/n1/owner.key
$T node --dir $D/n2 --disk 1G --ram 256M --threads 2 > $D/n2.log 2>&1 & NP[2]=$!
for i in $(seq 1 90); do [ "$($T ctl $API health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl $API health)" = green ] && ok "a swarm of two nodes, green" || { bad "not green"; exit 1; }
$T data add $D/corpus.txt --master $API > /dev/null 2>&1
prec() { curl -s http://$API/status | jget "d['serving']['precision']"; }
for i in $(seq 1 60); do [ "$(prec)" = int8 ] && break; sleep 1; done
[ "$(prec)" = int8 ] && ok "before the gate: the int8 copy serves as soon as it is complete (the gate is off)" || bad "no int8 serving at first: $(prec)"
$T ctl $API int8gate on > /dev/null; sleep 3
[ "$(prec)" = float32 ] && ok "gate on, nothing approved yet: float32 answers" || bad "gate on but precision is $(prec)"
echo "== a limit nobody can meet: rejected"
$T int8 gate --master $API --max-gap -1 --windows 40 --dir $D/g1 > $D/g1.out 2>&1; grep -q REJECTED $D/g1.out && ok "$(grep 'int8 gate' $D/g1.out | cut -c1-150)" || bad "no rejection: $(tail -2 $D/g1.out)"
sleep 3; [ "$(prec)" = float32 ] && ok "after the rejection: still float32" || bad "precision $(prec) after a rejection"
[ "$(curl -s http://$API/status | jget "d['serving']['int8_gate']['ok']")" = False ] && ok "/status says: rejected" || bad "status does not say rejected"
echo "== the real limit: approved"
$T int8 gate --master $API --windows 40 --dir $D/g2 > $D/g2.out 2>&1; grep -q APPROVED $D/g2.out && ok "$(grep 'int8 gate' $D/g2.out | cut -c1-150)" || bad "no approval: $(tail -2 $D/g2.out)"
for i in $(seq 1 30); do [ "$(prec)" = int8 ] && break; sleep 1; done
[ "$(prec)" = int8 ] && ok "after the approval: the int8 copy serves again" || bad "precision $(prec) after an approval"
$T ctl $API int8gate | grep -q "approved" && ok "ctl int8gate: $($T ctl $API int8gate | cut -c1-140)" || bad "ctl int8gate"
$T ctl $API int8gate off > /dev/null; echo; [ $fail = 0 ] && echo "PASS: the int8 quality gate" || { echo "FAIL"; exit 1; }
