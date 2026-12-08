#!/bin/bash
# Widening a running swarm (ctl grow --widen K): train a little, double d, check that the model is complete and answers, that the loss carries on from where it was (the grown model is nearly the old one),
# and that training goes on and keeps improving. ARCH=llama KVH=2 runs it with the Llama-style blocks and grouped-query attention.
export SYNCZERO_BEACON=off SYNCZERO_NO_UPNP=1
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_widen}; M=127.0.0.1:${SYNCZERO_HTTP_PORT:-7080}
DIMS="--d 64 --heads 4 --layers 3 --ctx 32 ${ARCH:+--arch $ARCH} ${KVH:+--kv-heads $KVH} ${EXPERTS:+--experts $EXPERTS --topk ${TOPK:-2}} ${EXGROUP:+--expert-group $EXGROUP}"; GROWARGS=${GROWARGS:---widen 2}; CPIDS=""
wipe_ram() { for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
rm -rf "$D"; mkdir -p "$D"; wipe_ram; trap 'kill $CPIDS 2>/dev/null; wipe_ram' EXIT; cat $HERE/src/*.hpp > $D/corpus.txt
$T cluster-init --dir $D/master $DIMS --replication 2 --seed 1 > /dev/null; export SYNCZERO_OWNER_KEY=$D/master/owner.key
$T master --dir $D/master --port ${SYNCZERO_CTL_PORT:-7000} --http ${SYNCZERO_HTTP_PORT:-7080} > $D/master.log 2>&1 & CPIDS="$CPIDS $!"; sleep 0.4
for i in 1 2 3 4; do $T worker --name w0$i --dir $D/w0$i --port $((7100+i)) --master 127.0.0.1:${SYNCZERO_CTL_PORT:-7000} --threads 2 > $D/w0$i.log 2>&1 & CPIDS="$CPIDS $!"; done
green() { for i in $(seq 1 120); do [ "$($T ctl $M health 2>/dev/null)" = green ] && return 0; sleep 1; done; return 1; }
green || { echo "FAIL: cluster did not become green"; exit 1; }
DT() { $T dtrain --master $M --data $D/corpus.txt --batch 4 --lr 3e-3 --log-every 1 "$@"; }
loss() { grep -E "^step +$2 +loss" $1 | awk '{print $4}'; }
echo "== train 40 steps at d=64"; DT --steps 40 > $D/t1.out 2>&1; L1=$(loss $D/t1.out 40); echo "  loss at step 40: $L1"
sleep 3; echo "== ctl grow $GROWARGS"; $T ctl $M grow $GROWARGS | tee $D/grow.out; grep -q "^grown" $D/grow.out || { echo "FAIL: the master did not grow the model"; exit 1; }
green || { echo "FAIL: the grown swarm did not become green"; exit 1; }
DD=$($T ctl $M status | grep -o "d [0-9]*," | head -1); echo "  model after: $($T ctl $M status | grep '^MODEL' | cut -c1-110)"
ask() { curl -s -m 60 localhost:${SYNCZERO_HTTP_PORT:-7080}/v1/messages -d '{"max_tokens":20,"temperature":0,"messages":[{"role":"user","content":"The "}]}' | python3 -c 'import sys,json; d=json.load(sys.stdin); print(len(d["content"][0]["text"]))' 2>/dev/null; }
A=0; for i in $(seq 1 30); do A=$(ask); [ "${A:-0}" -gt 0 ] 2>/dev/null && break; sleep 2; done   # (right after a growth the swarm may still be re-routing and repairing: up to a minute to answer)
echo "  the grown model answers ($A characters)"
echo "== train on to step 70 (the loss should carry on from $L1)"; DT --steps 70 > $D/t2.out 2>&1; L2=$(loss $D/t2.out 41); L3=$(loss $D/t2.out 70); echo "  step 41: $L2, step 70: $L3"
python3 - "$L1" "$L2" "$L3" "$A" <<'PY'
import sys; l1,l2,l3=map(float,sys.argv[1:4]); a=int(sys.argv[4] or 0)
ok = a>0 and abs(l2-l1) < 0.5 and l3 < l2+0.05
print(("PASS" if ok else "FAIL")+": loss %.3f before, %.3f right after widening, %.3f after 30 more steps; answers %d chars" % (l1,l2,l3,a)); sys.exit(0 if ok else 1)
PY
