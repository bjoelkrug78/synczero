#!/bin/bash
# Token accounts: everybody, owner and leader machine included (unless the owner turns owner-free on), starts at 0 tokens and must earn them.
#   1) a browser identity (X-Swarm-Web) from another machine has no tokens: HTTP 402, /account shows 0
#   2) the owner credits it: the question is answered, the balance drops by what was used (unused tokens come back)
#   3) the leader's own machine and, with lan-free on, a private-network machine are not charged; with it off they are not exempt
unset SYNCZERO_FREE_ASKS
export SYNCZERO_NO_GEOIP=1
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47317}
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_accounts}
DIMS="--d 64 --heads 4 --layers 3 --ctx 32"; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D"
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 0.3; for p in $(pgrep -f "[s]ynczero master --dir $D.*--child"); do kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
LANIP=$(hostname -I 2>/dev/null | tr ' ' '\n' | grep -v '^127\.' | grep -E '^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$' | head -1)
[ -z "$LANIP" ] && { echo "  no network address: skipped"; exit 0; }
HOSTFLAG="--host $LANIP --api-host 0.0.0.0"
node() { $T node --dir $D/n$1 --disk 1G --ram 256M --threads 2 $HOSTFLAG "${@:2}" > $D/n$1.log 2>&1 & NP[$1]=$!; }
port() { for i in $(seq 1 100); do [ -s $D/n$1/api.port ] && { cat $D/n$1/api.port; return; }; sleep 0.1; done; }
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
WID=abcd1234efgh5678
body() { echo "{\"max_tokens\":$1,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"hello swarm\"}]}"; }
rpost() { local n=$1; shift; local a=(); for h in "$@"; do a+=(-H "$h"); done; curl -s -m 60 --interface $LANIP -o $D/resp -w '%{http_code}' "${a[@]}" http://$LANIP:$P1/v1/messages -d "$(body $n)"; }
bal() { curl -s -m 5 --interface $LANIP -H "x-swarm-web: $WID" http://$LANIP:$P1/account | jget 'int(d["balance"])'; }

echo "== two nodes"
node 1 --new $DIMS --replication 2; P1=$(port 1); node 2; port 2 > /dev/null
for i in $(seq 1 90); do [ "$($T ctl 127.0.0.1:$P1 health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl 127.0.0.1:$P1 health)" = green ] && ok "green" || { bad "not green"; exit 1; }
LEADER=$(curl -s -m 5 http://127.0.0.1:$P1/status | jget 'd["master"]["address"]'); export SYNCZERO_OWNER_KEY=$D/n1/owner.key
$T ctl $LEADER budget lan-free off > /dev/null 2>&1 && ok "lan-free off (the private network is not exempt)" || bad "ctl budget lan-free"

echo; echo "== 1) a new browser account holds 0 tokens"
[ "$(bal)" = 0 ] && ok "balance 0" || bad "balance '$(bal)'"
C=$(rpost 10 "x-swarm-web: $WID"); [ "$C" = 402 ] && ok "question refused: HTTP 402 ($(jget 'd["error"]["type"]' < $D/resp))" || bad "HTTP $C"
C=$(rpost 10); [ "$C" = 403 ] || [ "$C" = 401 ] || [ "$C" = 402 ] && ok "no identity from another machine: refused (HTTP $C)" || bad "anonymous HTTP $C"

echo; echo "== 2) the owner credits it"
$T ctl $LEADER accounts credit web:$WID 500 > /dev/null 2>&1; sleep 1
[ "$(bal)" = 500 ] && ok "balance 500" || bad "balance '$(bal)'"
C=$(rpost 10 "x-swarm-web: $WID"); B=$(bal)
if [ "$C" = 200 ] && [ "$B" -lt 500 ] && [ "$B" -gt 450 ]; then ok "answered, balance now $B (what was not used came back)"; else bad "HTTP $C balance $B"; fi
$T ctl $LEADER accounts 2>&1 | grep -q "web:$WID\|browser\|web" && ok "ctl accounts lists it" || bad "ctl accounts"

echo; echo "== 3) the leader's own machine is free; lan-free on frees the private network"
C=$(curl -s -m 60 -o /dev/null -w '%{http_code}' http://$LEADER/v1/messages -d "$(body 5)"); [ "$C" = 402 ] && ok "everybody pays, also the leader's own machine: HTTP 402 before it has earned" || bad "own machine HTTP $C"
[ "$(curl -s -m 5 http://$LEADER/account | jget 'd.get("via_node")')" = True ] && ok "the dashboard of the owner's network shows the node account that pays for its questions" || bad "/account without header: $(curl -s -m 5 http://$LEADER/account | head -c 150)"
$T ctl $LEADER budget owner-free on > /dev/null 2>&1; C=$(curl -s -m 60 -o /dev/null -w '%{http_code}' http://$LEADER/v1/messages -d "$(body 5)"); [ "$C" = 200 ] && ok "owner-free on: the owner's machine is not charged: HTTP 200" || bad "owner-free HTTP $C"
C=$(curl -s -m 60 -o /dev/null -w '%{http_code}' http://127.0.0.1:$P1/v1/messages -d "$(body 5)"); [ "$C" = 402 ] && ok "through the node's own gateway the NODE pays, and it has earned nothing yet: HTTP 402" || bad "gateway HTTP $C"
$T ctl $LEADER budget lan-free on > /dev/null 2>&1
# (a private-network machine cannot be told from this machine on one computer: that case is checked by the owner on the real network)
$T ctl $LEADER budget lan-free on 2>&1 | grep -q '"lan_free":true' && ok "lan-free on is accepted" || bad "lan-free on"
echo; [ $fail = 0 ] && echo PASS || echo FAIL; exit $fail
