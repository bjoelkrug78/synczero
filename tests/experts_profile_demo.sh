#!/bin/bash
# What each expert is expert in (docs/EXPERTS.md): `synczero experts profile --post` runs corpus windows through the swarm's model, counts what the router does and tells the leader: the status lists the experts with their
# share of the load and favourite tokens, /data/expertmap says which chunk goes to which expert.
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47556} SYNCZERO_CTL_PORT=${SYNCZERO_CTL_PORT:-17756} SYNCZERO_HTTP_PORT=${SYNCZERO_HTTP_PORT:-17755} SYNCZERO_NO_UPNP=1 SYNCZERO_NO_HELPERS=1
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/synczero_expprof}; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 1; for p in $(ps -eo pid,args | grep "[s]ynczero.* $D/" | awk '{print $1}'); do kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; true; }
trap cleanup EXIT
for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done
rm -rf "$D"; mkdir -p "$D/home"; export HOME=$D/home; cat $HERE/src/model.hpp $HERE/src/master.hpp $HERE/src/net.hpp $HERE/README.md > $D/corpus.txt
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
$T node --dir $D/n1 --disk 1G --ram 256M --threads 2 --new --d 64 --heads 4 --layers 2 --ctx 32 --ff 128 --experts 4 --topk 2 --replication 2 > $D/n1.log 2>&1 & NP[1]=$!
for i in $(seq 1 60); do [ -s $D/n1/api.port ] && break; sleep 1; done; API=127.0.0.1:$(cat $D/n1/api.port); export SYNCZERO_OWNER_KEY=$D/n1/owner.key
$T node --dir $D/n2 --disk 1G --ram 256M --threads 2 > $D/n2.log 2>&1 & NP[2]=$!
for i in $(seq 1 90); do [ "$($T ctl $API health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl $API health)" = green ] && ok "a swarm of two nodes with 4 experts, green" || { bad "not green"; exit 1; }
$T data add $D/corpus.txt --chunk 64K --master $API > /dev/null 2>&1
$T ctl $API train off > /dev/null 2>&1; sleep 2
$T experts profile --master $API --chunks 6 --chunk-windows 3 --post --dir $D/p > $D/prof.out 2>&1; cat $D/prof.out | cut -c1-160 | sed 's/^/    /'
[ "$(grep -c '^  expert ' $D/prof.out)" = 4 ] && ok "four experts profiled" || bad "expert lines: $(grep -c '^  expert ' $D/prof.out)"
SUM=$(grep '^  expert ' $D/prof.out | sed 's/.*expert [0-9]* *\([0-9.]*\)%.*/\1/' | python3 -I -c "import sys; print(round(sum(float(x) for x in sys.stdin.read().split())))"); [ "$SUM" = 100 ] && ok "the shares add up to 100%" || bad "shares add up to $SUM"
grep -q "posted to the leader" $D/prof.out && ok "posted to the leader" || bad "not posted"
[ "$(curl -s http://$API/status | jget "len(d['serving']['experts_profile']['experts'])")" = 4 ] && ok "/status lists the 4 experts" || bad "no experts in /status"
[ "$(curl -s http://$API/data/expertmap | jget "len(d['chunks'])")" -ge 3 ] && ok "/data/expertmap says where $(curl -s http://$API/data/expertmap | jget "len(d['chunks'])") chunks go" || bad "no expert map"
echo; [ $fail = 0 ] && echo "PASS: the expert profile" || { echo "FAIL"; exit 1; }
