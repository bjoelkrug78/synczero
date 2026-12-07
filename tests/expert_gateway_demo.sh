#!/bin/bash
# The gateway (docs/EXPERTS.md): with `ctl serve experts M` a request is answered with the M experts its prompt needs most (the profile's token table says which): the router is masked to them on the nodes, and a group of experts
# that got no tokens is not asked at all. Checked: the swarm answers; the experts that are not allowed take no token slots during the requests; with `all` every expert is used again.
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47536} SYNCZERO_CTL_PORT=${SYNCZERO_CTL_PORT:-17736} SYNCZERO_HTTP_PORT=${SYNCZERO_HTTP_PORT:-17735} SYNCZERO_NO_UPNP=1 SYNCZERO_NO_HELPERS=1
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/synczero_gateway}; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 1; for p in $(ps -eo pid,args | grep "[s]ynczero.* $D/" | awk '{print $1}'); do kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; true; }
trap cleanup EXIT
for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done
rm -rf "$D"; mkdir -p "$D/home"; export HOME=$D/home; cat $HERE/src/model.hpp $HERE/src/master.hpp $HERE/src/net.hpp $HERE/README.md > $D/corpus.txt
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
$T node --dir $D/n1 --disk 1G --ram 256M --threads 2 --new --d 64 --heads 4 --layers 2 --ctx 32 --ff 128 --experts 4 --topk 2 --expert-group 2 --replication 2 > $D/n1.log 2>&1 & NP[1]=$!
for i in $(seq 1 60); do [ -s $D/n1/api.port ] && break; sleep 1; done; API=127.0.0.1:$(cat $D/n1/api.port); export SYNCZERO_OWNER_KEY=$D/n1/owner.key
$T node --dir $D/n2 --disk 1G --ram 256M --threads 2 > $D/n2.log 2>&1 & NP[2]=$!
for i in $(seq 1 90); do [ "$($T ctl $API health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl $API health)" = green ] && ok "a swarm of two nodes, 4 experts in 2 group shards, green" || { bad "not green"; exit 1; }
$T data add $D/corpus.txt --chunk 64K --master $API > /dev/null 2>&1; $T ctl $API train off > /dev/null 2>&1; sleep 2
$T experts profile --master $API --chunks 6 --chunk-windows 3 --post --dir $D/p > $D/prof.out 2>&1; grep -q "posted to the leader" $D/prof.out && ok "profiled, with the token table" || { bad "no profile: $(tail -2 $D/prof.out)"; exit 1; }
ask() { curl -s -m 60 http://$API/v1/messages -d '{"max_tokens":6,"temperature":0,"messages":[{"role":"user","content":"The model keeps its weights in "}]}' | jget "len(d['content'][0]['text'])"; }
counts() { $T ctl $API experts --raw | python3 -I -c "import sys,json; d=json.load(sys.stdin); E=int(d['experts']); t=[0]*E
for L in d['layers']:
  for e,c in enumerate(L['counts']): t[e]+=c
print(' '.join(str(x) for x in t))"; }
[ "$(ask)" -gt 0 ] && ok "all experts: it answers" || bad "no answer with all experts"
B=$(counts); $T ctl $API serve experts 2 > /dev/null; sleep 1; [ "$(curl -s http://$API/status | jget "d['serving']['experts_subset']")" = 2 ] && ok "serving with 2 experts per request (status says so)" || bad "status does not say 2"
for i in 1 2 3; do A=$(ask); done; [ "${A:-0}" -gt 0 ] && ok "a request is answered with 2 experts" || bad "no answer with 2 experts"
Af=$(counts); python3 -I - "$B" "$Af" <<'PY' && ok "the experts that were not allowed took no token slots during the requests" || bad "all experts kept working: before [$B] after [$Af]"
import sys; b=list(map(int,sys.argv[1].split())); a=list(map(int,sys.argv[2].split())); grown=[a[i]-b[i] for i in range(len(a))]
print("  new token slots per expert:", grown); sys.exit(0 if sum(1 for g in grown if g==0)>=2 and sum(grown)>0 else 1)
PY
$T ctl $API serve experts all > /dev/null; sleep 1; B2=$(counts); [ "$(ask)" -gt 0 ] && ok "back to all experts: it answers" || bad "no answer after all"; A2=$(counts)
python3 -I - "$B2" "$A2" <<'PY' && ok "and every expert is used again" || bad "some expert took no slots with all allowed: [$B2] -> [$A2]"
import sys; b=list(map(int,sys.argv[1].split())); a=list(map(int,sys.argv[2].split())); sys.exit(0 if all(a[i]>b[i] for i in range(len(a))) else 1)
PY
echo; [ $fail = 0 ] && echo "PASS: the gateway answers a request with the experts its prompt needs" || { echo "FAIL"; exit 1; }
