#!/bin/bash
# Earned tokens at the browser door (v0.9.3): a browser (headless Firefox, opened with a recovery link ?id=...) helps, its updates are integrated and its ACCOUNT earns tokens; it can then ask the swarm
# a question from that account; a junk update (not an update at all) earns nothing, five of them shut the address out of earning, and an account that never helped has 0 tokens and is refused (402). Needs firefox (skipped without).
unset SYNCZERO_NO_HELPERS SYNCZERO_FREE_ASKS; export SYNCZERO_NO_GEOIP=1 SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47598} SYNCZERO_CTL_PORT=${SYNCZERO_CTL_PORT:-17789} SYNCZERO_HTTP_PORT=${SYNCZERO_HTTP_PORT:-17788} SYNCZERO_NO_UPNP=1
HP=${HP:-17787}; HERE=$(cd "$(dirname "$0")/.." && pwd); D=${D:-/tmp/synczero_junk_accounts}; fail=0; NP=(); FF=""
command -v firefox > /dev/null || { echo "SKIP: no firefox"; exit 0; }
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
cleanup() { kill $FF ${NP[@]} 2>/dev/null; sleep 1; for p in $(ps -eo pid,args | grep "[s]ynczero.* $D/" | awk '{print $1}'); do kill -9 $p 2>/dev/null; done; pkill -9 -f "profile $D/ff" 2>/dev/null; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; true; }
trap cleanup EXIT
for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done   # (the RAM state of an earlier, killed run of this demo)
rm -rf "$D"; mkdir -p "$D/home" "$D/bin"; export HOME=$D/home; cp "${T:-$HERE/build/synczero}" $D/bin/synczero; cp -r $HERE/web $D/bin/web; T=$D/bin/synczero
cat $HERE/src/model.hpp $HERE/src/master.hpp $HERE/src/net.hpp > $D/corpus.txt
$T node --dir $D/n1 --disk 1G --ram 256M --threads 2 --new --d 64 --heads 4 --layers 3 --ctx 32 --ff 256 --replication 2 --helper-port $HP > $D/n1.log 2>&1 & NP[1]=$!
for i in $(seq 1 60); do [ -s $D/n1/api.port ] && break; sleep 1; done; API=127.0.0.1:$(cat $D/n1/api.port); export SYNCZERO_OWNER_KEY=$D/n1/owner.key
$T node --dir $D/n2 --disk 1G --ram 256M --threads 2 > $D/n2.log 2>&1 & NP[2]=$!
for i in $(seq 1 90); do [ "$($T ctl $API health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl $API health)" = green ] && ok "a swarm of two nodes, green" || { bad "not green"; exit 1; }
$T data add $D/corpus.txt --master $API > /dev/null 2>&1; $T ctl $API train on --batch 4 --no-grow > /dev/null 2>&1
for i in $(seq 1 90); do grep -q "started the trainer" $D/n1.log && break; sleep 1; done
grep -q "started the trainer" $D/n1.log && ok "the swarm trains by itself" || { bad "no training: $(tail -3 $D/n1.log | cut -c1-150)"; exit 1; }
grep -q "browser helpers are welcome" $D/n1.log && ok "the seed keeps the helper page open: $(grep -m1 'welcome' $D/n1.log | cut -c1-140)" || bad "no helper door announced"
for i in $(seq 1 60); do [ "$(curl -s -o /dev/null -w %{http_code} http://127.0.0.1:$HP/helper)" = 200 ] && break; sleep 1; done

EARNER=recovery1234abcd5678; POOR=neverhelped9876zyxw
bal() { curl -s -m 5 -H "X-Id: $1" http://127.0.0.1:$HP/h/account | python3 -I -c "import sys,json; print(int(json.load(sys.stdin)['balance']))" 2>/dev/null; }
echo "== a browser comes with a recovery link and helps"
[ "$(bal $EARNER)" = 0 ] && ok "its account starts at 0" || bad "start balance '$(bal $EARNER)'"
mkdir -p $D/ff; (timeout 150 firefox --headless --profile $D/ff "http://127.0.0.1:$HP/helper?auto=1&id=$EARNER" > /dev/null 2>&1 &); FF=$!
for i in $(seq 1 90); do [ "$(bal $EARNER)" -gt 0 ] 2>/dev/null && break; sleep 1; done
B=$(bal $EARNER); [ "${B:-0}" -gt 0 ] && ok "the browser's work was integrated and its account earned $B tokens" || bad "no tokens earned (balance '$B')"
[ "$(bal $POOR)" = 0 ] && ok "another account that never helped still holds 0" || bad "poor account has '$(bal $POOR)'"
kill $FF 2>/dev/null; pkill -9 -f "profile $D/ff" 2>/dev/null; sleep 2
echo; echo "== it asks a question from its account"
Q='{"max_tokens":8,"temperature":0,"messages":[{"role":"user","content":"hello swarm"}]}'
C=$(curl -s -m 60 -o $D/ans.json -w '%{http_code}' -H "X-Id: $EARNER" -H 'content-type: application/json' -d "$Q" http://127.0.0.1:$HP/h/ask); B2=$(bal $EARNER)
[ "$C" = 200 ] && [ "${B2:-0}" -lt "${B:-0}" ] && ok "answered (HTTP 200), balance $B -> $B2" || bad "ask HTTP $C, balance $B -> $B2: $(head -c 200 $D/ans.json)"
sleep 3
C=$(curl -s -m 60 -o $D/ans2.json -w '%{http_code}' -H "X-Id: $POOR" -H 'content-type: application/json' -d "$Q" http://127.0.0.1:$HP/h/ask)
grep -q insufficient_tokens $D/ans2.json && ok "an account that never helped is refused: insufficient_tokens ($(python3 -I -c "import json;print(json.load(open('$D/ans2.json'))['error']['message'][:60])" 2>/dev/null)...)" || bad "poor ask HTTP $C: $(head -c 200 $D/ans2.json)"
echo; echo "== junk earns nothing"
BJ=$(bal $POOR); LAST=0
for i in 1 2 3 4 5 6; do LAST=$(curl -s -m 10 -o /dev/null -w '%{http_code}' -X POST -H "X-Id: $POOR" -H "X-Base: 0" -H "X-Fmt: f32" -H "X-Tokens: 99999999" --data-binary "this is not an update" http://127.0.0.1:$HP/h/push); sleep 2.5; done
[ "$(bal $POOR)" = "$BJ" ] && ok "six junk updates: the account still holds $BJ" || bad "junk earned tokens: '$(bal $POOR)'"
[ "$LAST" = 429 ] && ok "after five refusals the address is shut out of earning (HTTP 429)" || bad "sixth junk push gave HTTP $LAST"
echo; [ $fail = 0 ] && echo PASS || { echo FAIL; exit 1; }
