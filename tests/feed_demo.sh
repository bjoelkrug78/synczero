#!/bin/bash
# scripts/corpus_feed.py: Wikipedia and FineWeb-Edu into the swarm, piece by piece (docs/DESIGN.md, "Where the training text comes from"). A fake Hugging Face hub (two datasets as parquet files with several row groups each) and
# a swarm of two small nodes. Checked:
#   1) --max-corpus: it stops at the limit; both sources are in the corpus with their licenses (`data sources`); the mix follows the ratio 1 : 3; Wikipedia articles start with their title
#   2) a second run goes on where the first stopped (--state): no document twice, none missing
#   3) when the swarm has no room (small disks) it stops with exit code 2 (--once) and what it did not store is not counted: the corpus is whole and the state says exactly what is in it
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47569} SYNCZERO_CTL_PORT=${SYNCZERO_CTL_PORT:-17700} SYNCZERO_HTTP_PORT=${SYNCZERO_HTTP_PORT:-17780}
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/synczero_feed}; fail=0; NP=(); export SYNCZERO=$T
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
cleanup() { kill ${NP[@]} $HUB 2>/dev/null; sleep 1; for p in $(ps -eo pid,args | grep "[s]ynczero.* $D/" | awk '{print $1}'); do kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
rm -rf "$D"; mkdir -p "$D"
python3 -c "import pyarrow" 2>/dev/null || { echo "  (pyarrow is not installed: this demo needs it)"; exit 0; }
cat > $D/hub.py <<'PY'
import http.server, json, os, socketserver, sys
import pyarrow as pa, pyarrow.parquet as pq
D = sys.argv[1]; FILES = {}
def wiki(k):
    docs = ["Article %d. " % (k * 120 + i) + ("Facts about subject %d are stated here. " % (k * 120 + i)) * 24 for i in range(120)]
    pq.write_table(pa.table({"id": [str(i) for i in range(120)], "title": ["Article %d" % (k * 120 + i) for i in range(120)], "text": docs}), D + "/w%d.parquet" % k, row_group_size=10)
    FILES["20231101.en/train-0000%d-of-00002.parquet" % k] = D + "/w%d.parquet" % k
def fine():
    docs = ["Web page %d. " % i + ("An educational passage number %d about the world. " % i) * 20 for i in range(900)]
    pq.write_table(pa.table({"text": docs, "score": [3.1] * 900}), D + "/f.parquet", row_group_size=15)
    FILES["data/CC-MAIN-2024-10/train-00000-of-00001.parquet"] = D + "/f.parquet"
wiki(0); wiki(1); fine()
DS = {"wikimedia/wikipedia": ("cc-by-sa-3.0", [p for p in FILES if p.startswith("2023")]), "HuggingFaceFW/fineweb-edu": ("odc-by", [p for p in FILES if p.startswith("data")])}
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def j(self, o):
        b = json.dumps(o).encode(); self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        p = self.path.split("?")[0]
        for ds, (lic, paths) in DS.items():
            if p == "/api/datasets/" + ds: return self.j({"sha": "f" * 40, "cardData": {"license": lic}, "tags": [], "gated": False})
            if p.startswith("/api/datasets/" + ds + "/tree/"): return self.j([{"type": "file", "path": q, "size": os.path.getsize(FILES[q])} for q in paths])
            pre = "/datasets/" + ds + "/resolve/"
            if p.startswith(pre):
                q = p[len(pre):].split("/", 1)[1]; q = q.replace("%2F", "/"); body = open(FILES[q], "rb").read(); rng = self.headers.get("Range"); a, b = 0, len(body) - 1
                if rng: x, y = rng.replace("bytes=", "").split("-"); a = int(x); b = min(int(y), len(body) - 1) if y else len(body) - 1
                self.send_response(206 if rng else 200)
                if rng: self.send_header("Content-Range", "bytes %d-%d/%d" % (a, b, len(body)))
                self.send_header("Content-Length", str(b - a + 1)); self.end_headers(); self.wfile.write(body[a:b + 1]); return
        self.send_response(404); self.end_headers()
class T(socketserver.ThreadingMixIn, http.server.HTTPServer): daemon_threads = True
s = T(("127.0.0.1", 0), H); open(D + "/hub.port", "w").write(str(s.server_address[1])); s.serve_forever()
PY
python3 $D/hub.py $D > $D/hub.log 2>&1 & HUB=$!
for i in $(seq 1 30); do [ -s $D/hub.port ] && break; sleep 0.5; done; EP=http://127.0.0.1:$(cat $D/hub.port)
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
status() { curl -s -m 5 http://$API/status; }
for i in 1 2; do $T node --dir $D/n$i --disk 1600K --ram 64M --threads 1 $( [ $i = 1 ] && echo "--new --d 32 --heads 2 --layers 1 --ctx 32 --ff 64 --replication 2" ) > $D/n$i.log 2>&1 & NP[$i]=$!; [ $i = 1 ] && sleep 4; done
for i in $(seq 1 60); do [ -s $D/n1/api.port ] && break; sleep 1; done; API=127.0.0.1:$(cat $D/n1/api.port); export SYNCZERO_OWNER_KEY=$D/n1/owner.key
for i in $(seq 1 60); do [ "$($T ctl $API health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl $API health)" = green ] && ok "two small nodes, green" || { bad "not green"; exit 1; }
FEED="python3 $HERE/scripts/corpus_feed.py --endpoint $EP --state $D/feed.json --work $D/work --master $API --piece 10K --chunk 64K --ratio wikipedia=1,fineweb-edu=3"
echo "== 1) a first run, up to 300K"
OUT=$($FEED --dry-run 2>&1); echo "$OUT" | grep -q "license cc-by-sa-3.0" && echo "$OUT" | grep -q "share-alike" && echo "$OUT" | grep -q "license odc-by" && ok "--dry-run lists both sources with their licenses, and says that Wikipedia's is share-alike" || bad "dry run: $OUT"
$FEED --max-corpus 300K --once > $D/feed1.log 2>&1; RC=$?
BYTES=$(status | jget "d['data']['bytes']"); [ $RC = 0 ] && [ "$BYTES" -ge 300000 ] && [ "$BYTES" -le 420000 ] && ok "stopped at the limit: $BYTES bytes in the corpus (exit code $RC)" || bad "rc=$RC, corpus $BYTES bytes: $(tail -3 $D/feed1.log | cut -c1-150)"
SRC=$($T data sources 2>&1); echo "$SRC" | grep -q "wikimedia/wikipedia" && echo "$SRC" | grep -q "HuggingFaceFW/fineweb-edu" && ok "both datasets are recorded as sources of the corpus" || bad "data sources: $SRC"
WB=$(python3 -I -c "import json; s=json.load(open('$D/feed.json'))['sources']; print(s['wikipedia']['bytes'], s['fineweb-edu']['bytes'])"); set -- $WB
python3 -I -c "import sys; w,f=$1,$2; sys.exit(0 if w > 0 and 1.8 <= f / w <= 4.5 else 1)" && ok "the mix follows the ratio 1 : 3: Wikipedia $1 bytes, FineWeb-Edu $2 bytes" || bad "mix: wikipedia $1, fineweb $2"
$T data cat > $D/corpus1.txt 2>/dev/null; grep -q "^Article [0-9]*$" $D/corpus1.txt && ok "Wikipedia articles start with their title ($(grep -m1 '^Article [0-9]*$' $D/corpus1.txt))" || bad "no titles in the corpus"
N1=$(grep -c "^<|endoftext|>$" $D/corpus1.txt)
echo "== 2) a second run goes on where the first stopped"
$FEED --pieces 2 --once > $D/feed2.log 2>&1; RC=$?; $T data cat > $D/corpus2.txt 2>/dev/null; N2=$(grep -c "^<|endoftext|>$" $D/corpus2.txt)
[ $RC = 0 ] && [ "$N2" -gt "$N1" ] && ok "two more pieces: $N1 -> $N2 documents" || bad "rc=$RC, documents $N1 -> $N2"
DUP=$(grep -E "^(Article [0-9]+\.|Web page [0-9]+\.)" $D/corpus2.txt | sort | uniq -d | wc -l); [ "$DUP" = 0 ] && ok "no document twice" || bad "$DUP documents twice"
echo "== a limit on the corpus in the swarm: it stops feeding while the swarm holds that much"
B1=$(status | jget "d['data']['bytes']"); $FEED --max-swarm-corpus 100K --once > $D/feedcap.log 2>&1; RC=$?; B2=$(status | jget "d['data']['bytes']")
[ $RC = 2 ] && [ "$B1" = "$B2" ] && grep -q "at its limit" $D/feedcap.log && ok "the swarm holds $B1 bytes, over the limit of 100K: nothing was fed (exit code 2: $(grep -m1 'at its limit' $D/feedcap.log | cut -c1-100))" || bad "limit: rc=$RC, $B1 -> $B2: $(tail -2 $D/feedcap.log | cut -c1-150)"
echo "== 3) the swarm runs out of room: exit code 2, and what was not stored is not counted"
$FEED --once > $D/feed3.log 2>&1; RC=$?
$T data cat > $D/corpus3.txt 2>/dev/null; N3=$(grep -c "^<|endoftext|>$" $D/corpus3.txt); SD=$(python3 -I -c "import json; s=json.load(open('$D/feed.json'))['sources']; print(sum(v['docs'] for v in s.values()))")
[ $RC = 2 ] && ok "no room: exit code 2 ($(grep -m1 'no room' $D/feed3.log | cut -c1-110))" || bad "rc=$RC: $(tail -2 $D/feed3.log | cut -c1-150)"
[ "$N3" = "$SD" ] && ok "the state and the corpus agree: $N3 documents" || bad "the corpus has $N3 documents, the state says $SD"
DUP=$(grep -E "^(Article [0-9]+\.|Web page [0-9]+\.)" $D/corpus3.txt | sort | uniq -d | wc -l); [ "$DUP" = 0 ] && ok "still no document twice" || bad "$DUP documents twice"
echo; [ $fail = 0 ] && echo "PASS: the feeder puts Wikipedia and FineWeb-Edu into the swarm in a ratio, resumes, and waits for room" || { echo "FAIL"; exit 1; }
