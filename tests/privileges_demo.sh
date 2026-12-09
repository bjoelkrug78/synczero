#!/bin/bash
# Privileges. Only the NODES of the swarm may USE the model (a machine that runs none is refused); only the OWNER may change it. The owner is a key pair made when the swarm is created (`node --new`): the public key is part of
# the replicated state, the private key stays in a file on the owner's machine. Everything that changes the model or the swarm - HTTP admin requests, and the commands the trainer
# and `push` send to workers - must be signed with it. Checked against a swarm of three nodes (created with one command, no cluster-init):
#   usage needs a node (and no credential on a machine that runs one); admin requests are refused without a credential, with garbage, with another swarm's key, with a replayed request; the owner's request works;
#   workers refuse training and push commands without the owner's lease (raw TCP, so no tool of ours is in between), and accept a valid one;
#   `dtrain` and `push` need the key (clear messages without it or with the wrong one) and WITH it distributed training is bit-identical to single-process training.
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47315}   # a private beacon port: never mix with a real swarm on this network
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_privileges}
DIMS="--d 64 --heads 4 --layers 3 --ctx 32"; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D/nohome"
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 0.3; for p in $(pgrep -f "[s]ynczero master --dir $D.*--child"); do kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
fp() { $T sum "$1" | cut -d' ' -f1; }
node() { $T node --dir $D/n$1 --disk 1G --ram 256M --threads 2 "${@:2}" > $D/n$1.log 2>&1 & NP[$1]=$!; }
port() { for i in $(seq 1 100); do [ -s $D/n$1/api.port ] && { cat $D/n$1/api.port; return; }; sleep 0.1; done; }
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
OWNERKEY=$D/n1/owner.key
# a signed admin request / a lease, made by the Python reference implementation (an independent check of the formats)
sign_admin() { python3 -I - "$OWNERKEY" "$1" "$2" "$3" <<PY
import sys, time, os, hashlib; sys.path.insert(0, "$HERE/tests"); import ed25519_ref as e
key, method, path, body = sys.argv[1:5]; seed = bytes.fromhex(open(key).read().split()[0]); exp = int(time.time()) + 60; nonce = os.urandom(16).hex()
msg = ("synczero-admin-v1\n%s\n%s\n%s\n%d\n%s" % (method, path, hashlib.sha512(body.encode()).hexdigest(), exp, nonce)).encode()
print("%d.%s.%s" % (exp, nonce, e.sign(seed, msg).hex()))
PY
}
lease() { python3 -I - "$OWNERKEY" <<PY
import sys, time; sys.path.insert(0, "$HERE/tests"); import ed25519_ref as e
seed = bytes.fromhex(open(sys.argv[1]).read().split()[0]); exp = int(time.time()) + 300
print("L1.%d.%s" % (exp, e.sign(seed, ("synczero-lease-v1\n%d" % exp).encode()).hex()))
PY
}
raw() {  # raw HOST PORT 'line': one command to a worker over a plain TCP connection; prints the reply line
  exec 3<>/dev/tcp/$1/$2; printf '%s\n' "$3" >&3; IFS= read -r -t 8 REPLY <&3; exec 3>&-; echo "$REPLY"
}

echo "== a swarm of three nodes, created by one command; the owner key is made with it"
node 1 --new $DIMS --replication 2; P1=$(port 1); node 2; node 3
for i in $(seq 1 90); do [ "$($T ctl 127.0.0.1:$P1 health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl 127.0.0.1:$P1 health)" = green ] && ok "green with 3 nodes" || { bad "not green"; exit 1; }
[ -f $OWNERKEY ] && [ "$(stat -c %a $OWNERKEY)" = 600 ] && ok "the owner key is in $OWNERKEY (mode 600); $(grep -m1 'owner key written' $D/n1.log | cut -c1-60)..." || bad "no owner key file"
LEADER=$(curl -s http://127.0.0.1:$P1/status | jget 'd["master"]["address"]'); PKP=$(curl -s http://127.0.0.1:$P1/status | jget 'd["master"]["owner"]')
[ -n "$PKP" ] && ok "the swarm's state carries the owner's PUBLIC key ($PKP...); leader at $LEADER" || bad "no owner in the status"
$T ctl 127.0.0.1:$P1 status | grep -q "^OWNER   key" && ok "ctl status says so: $($T ctl 127.0.0.1:$P1 status | grep '^OWNER' | cut -c1-110)" || bad "ctl status does not show the owner"

echo; echo "== using the model is for the nodes of the swarm: no credential is needed on a machine that runs one"
A=$($T ask "hello" --node 127.0.0.1:$P1 --max-tokens 20 --temperature 0 | head -c 100); [ -n "$A" ] && ok "ask through this machine's node needs no credential (the node vouches for its own operator)" || bad "ask does not work"
C=$(curl -s -m 30 -o /dev/null -w '%{http_code}' http://$LEADER/v1/messages -d '{"max_tokens":8,"messages":[{"role":"user","content":"hi"}]}'); [ "$C" = 200 ] && ok "and so does a plain request to the leader from this machine (HTTP $C)" || bad "plain request: HTTP $C"
C=$(curl -s -m 30 -o $D/resp.json -w '%{http_code}' -H "X-Swarm-Client: 203.0.113.9" http://$LEADER/v1/messages -d '{"max_tokens":8,"messages":[{"role":"user","content":"hi"}]}'); [ "$C" = 403 ] && ok "a client on a machine that runs no node is refused: HTTP $C - $(jget 'd["error"]["message"][:90]' < $D/resp.json)" || bad "a client of another machine: HTTP $C"

echo; echo "== administering needs the owner's signature (HTTP)"
code() { curl -s -o $D/resp.json -w '%{http_code}' "$@"; }
C=$(code -X POST http://$LEADER/admin/replication -d '{"replication":3}'); [ "$C" = 401 ] && ok "no credential: HTTP $C - $(jget 'd["error"]["message"][:80]' < $D/resp.json)" || bad "no credential: HTTP $C"
C=$(code -X POST http://$LEADER/admin/replication -d '{"replication":3}' -H "X-Swarm-Owner: $(( $(date +%s) + 60 )).aaaaaaaaaaaaaaaa.$(printf '0%.0s' $(seq 1 128))"); [ "$C" = 401 ] && ok "a made-up signature: HTTP $C - $(jget 'd["error"]["message"][:70]' < $D/resp.json)" || bad "made-up signature: HTTP $C"
$T owner init --out $D/other.key > /dev/null 2>&1
OUT=$($T ctl $LEADER replication 3 --owner-key $D/other.key 2>&1); echo "$OUT" | grep -q "HTTP 401" && ok "another key (not this swarm's owner): refused - $(echo "$OUT" | head -1 | cut -c1-100)" || bad "another key was not refused: $OUT"
[ "$($T ctl 127.0.0.1:$P1 status | grep -c 'replication R=2')" -ge 1 ] && ok "replication is still 2" || bad "replication changed"
H=$(sign_admin POST /admin/replication '{"replication":3}'); C=$(code -X POST http://$LEADER/admin/replication -d '{"replication":3}' -H "X-Swarm-Owner: $H"); [ "$C" = 200 ] && ok "the owner's signed request (made by the Python reference): HTTP $C" || bad "signed request: HTTP $C $(cat $D/resp.json | cut -c1-100)"
C=$(code -X POST http://$LEADER/admin/replication -d '{"replication":3}' -H "X-Swarm-Owner: $H"); [ "$C" = 401 ] && ok "the same signed request again (a replay): HTTP $C - $(jget 'd["error"]["message"][:60]' < $D/resp.json)" || bad "replay: HTTP $C"
H=$(sign_admin POST /admin/replication '{"replication":3}'); C=$(code -X POST http://$LEADER/admin/replication -d '{"replication":1}' -H "X-Swarm-Owner: $H"); [ "$C" = 401 ] && ok "a signature for another body is refused: HTTP $C" || bad "a body swap was accepted: HTTP $C"
export SYNCZERO_OWNER_KEY=$OWNERKEY   # from here on the CLI finds the owner's key like the owner's own machine would
$T ctl $LEADER replication 2 > /dev/null 2>&1 && ok "ctl with the owner key (found through \$SYNCZERO_OWNER_KEY) works: replication back to 2" || bad "ctl with the owner key failed"

echo; echo "== workers refuse commands that change the model without the owner's lease (raw TCP)"
WADDR=$(curl -s http://127.0.0.1:$P1/status | jget 'd["nodes"][0]["address"]'); WH=${WADDR%:*}; WP=${WADDR#*:}
R=$(raw $WH $WP 'TZERO'); echo "$R" | grep -q "ERR forbidden" && ok "TZERO with no lease: '$(echo $R | cut -c1-90)'" || bad "TZERO was not refused: '$R'"
R=$(raw $WH $WP "~L1.9999999999.$(printf '0%.0s' $(seq 1 128)) TZERO"); echo "$R" | grep -q "ERR forbidden" && ok "TZERO with a made-up lease: '$(echo $R | cut -c1-90)'" || bad "made-up lease: '$R'"
R=$(raw $WH $WP 'PUT emb 99'); echo "$R" | grep -q "ERR forbidden" && ok "PUT (push) with no lease: refused" || bad "PUT was not refused: '$R'"
R=$(raw $WH $WP 'TSNAPGC 0'); echo "$R" | grep -q "ERR forbidden" && ok "TSNAPGC (deletes snapshot files) with no lease: refused" || bad "TSNAPGC was not refused: '$R'"
L=$(lease); R=$(raw $WH $WP "~$L TZERO"); [ "$R" = "OK" ] && ok "TZERO with a valid lease (made by the Python reference): OK" || bad "valid lease refused: '$R'"
R=$(raw $WH $WP 'WHO'); echo "$R" | grep -q "^OK" && ok "commands that do not change the model (WHO) need nothing" || bad "WHO: '$R'"

echo; echo "== training and push need the key; with it the result is bit-identical to single-process training"
cat "$HERE"/src/*.hpp > $D/corpus.txt; STEPS=24
$T init $D/ref --nodes 1 $DIMS --seed 1 > /dev/null; $T train $D/ref --data $D/corpus.txt --steps $STEPS --batch 4 --lr 3e-3 --log-every 1000 > /dev/null 2>&1; REF=$(fp $D/ref)
OUT=$(env -u SYNCZERO_OWNER_KEY HOME=$D/nohome $T dtrain --master $LEADER --data $D/corpus.txt --steps $STEPS --batch 4 2>&1); RC=$?
[ $RC != 0 ] && echo "$OUT" | grep -q "needs the owner's key" && ok "dtrain without the key stops at once: '$(echo "$OUT" | head -1 | cut -c1-120)'" || bad "dtrain without a key: rc $RC, '$(echo "$OUT" | head -1)'"
OUT=$($T dtrain --master $LEADER --data $D/corpus.txt --steps $STEPS --batch 4 --owner-key $D/other.key 2>&1); RC=$?
[ $RC != 0 ] && echo "$OUT" | grep -q "is not this swarm's" && ok "dtrain with another key: '$(echo "$OUT" | head -1 | cut -c1-120)'" || bad "dtrain with the wrong key: rc $RC, '$(echo "$OUT" | head -1)'"
$T dtrain --master $LEADER --data $D/corpus.txt --steps $STEPS --batch 4 --lr 3e-3 --log-every 100 --microbatches 2 --snapshot-every 10 > $D/dtrain.log 2>&1; RC=$?
rm -rf $D/pulled; $T pull $D/pulled --master $LEADER > /dev/null 2>&1; G=$(fp $D/pulled)
[ $RC = 0 ] && [ "$G" = "$REF" ] && ok "dtrain with the owner key (leases carried through chained steps and replica updates): $STEPS steps, weights IDENTICAL to single-process training ($G)" || bad "dtrain with the key: rc $RC, weights $G vs $REF; $(tail -2 $D/dtrain.log | tr '\n' ' ' | cut -c1-200)"
OUT=$(env -u SYNCZERO_OWNER_KEY HOME=$D/nohome $T push $D/ref --master $LEADER 2>&1); RC=$?
[ $RC != 0 ] && echo "$OUT" | grep -q "HTTP 401" && ok "push without the key is refused before anything is touched: '$(echo "$OUT" | tail -1 | cut -c1-110)'" || bad "push without a key: rc $RC '$OUT'"
OUT=$($T push $D/ref --master $LEADER 2>&1); RC=$?; rm -rf $D/pulled2; $T pull $D/pulled2 --master $LEADER > /dev/null 2>&1
[ $RC = 0 ] && [ "$(fp $D/pulled2)" = "$REF" ] && ok "push with the key works (back in service, $(echo "$OUT" | tail -1 | cut -c1-60))" || bad "push with the key: rc $RC; $(echo "$OUT" | tail -2 | tr '\n' ' ' | cut -c1-200)"
A2=$($T ask "hello" --node 127.0.0.1:$P1 --max-tokens 20 --temperature 0 | head -c 100); [ -n "$A2" ] && ok "and the model is in service for the nodes afterwards" || bad "no answer after push"
[ $fail = 0 ] && echo "PASS: the nodes use the model, only the owner may change it" || { echo "FAIL"; exit 1; }
