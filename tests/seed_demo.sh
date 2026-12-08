#!/bin/bash
# `synczero seed` (docs/ZERO-CONFIG.md, "The seed"): the first node of a swarm sets itself up from nothing - against a FAKE Hugging Face hub (parquet files for Wikipedia, FineWeb-Edu and Cosmopedia). Checked: it asks nothing once told
# --yes; fetches text from every source, learns a tokenizer from the mix, chooses the model's shape from the memory it may use, creates the swarm with that tokenizer and the fixed ports, saves the settings, and the node itself
# then feeds the corpus (every source in it, with its license) without anybody running anything; a plain `synczero` afterwards starts the same node again. Needs python3 with pyarrow (skipped without).
export SYNCZERO_BEACON=off SYNCZERO_NO_UPNP=1 SYNCZERO_NO_HELPERS=1 SYNCZERO_PEERS=off SYNCZERO_NO_PEERS=1
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/synczero_seed}; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
cleanup() { kill ${NP[@]} $HUB 2>/dev/null; sleep 1; for p in $(ps -eo pid,args | grep "[s]ynczero.* $D/" | awk '{print $1}'); do kill -9 $p 2>/dev/null; done; for p in $(ps -eo pid,args | grep "[c]orpus_feed.py.*$D/" | awk '{print $1}'); do kill $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; true; }
trap cleanup EXIT
python3 -c "import pyarrow" 2>/dev/null || { echo "  (pyarrow is not installed: this demo needs it)"; exit 0; }
for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done
rm -rf "$D"; mkdir -p "$D/home"
cat > $D/hub.py <<'PY'
import http.server, json, os, socketserver, sys
import pyarrow as pa, pyarrow.parquet as pq
D = sys.argv[1]; FILES = {}; DS = {}
def put(ds, lic, path, cols, n=240, rg=20):
    docs = ["%s %d. " % (path.split("/")[0][:6], i) + ("A sentence of %s about the world and its swarms, number %d. " % (ds.split("/")[1], i)) * 30 for i in range(n)]
    t = {"text": docs}
    if "title" in cols: t["title"] = ["Title %d" % i for i in range(n)]
    f = D + "/f%d.parquet" % len(FILES); pq.write_table(pa.table(t), f, row_group_size=rg); FILES[(ds, path)] = f
    DS.setdefault(ds, (lic, []))[1].append(path)
for k in range(3): put("wikimedia/wikipedia", "cc-by-sa-3.0", "20231101.en/train-0000%d-of-00041.parquet" % k, ["title"])
put("HuggingFaceFW/fineweb-edu", "odc-by", "sample/10BT/000_00000.parquet", [])
for k in range(3): put("HuggingFaceFW/fineweb-edu", "odc-by", "data/CC-MAIN-2024-1%d/train-00000-of-00001.parquet" % k, [])
for p in ("data/stories/train-00000-of-00043.parquet", "data/stories/train-00001-of-00043.parquet", "data/khanacademy/train-00000-of-00001.parquet", "data/auto_math_text/train-00000-of-00018.parquet", "data/auto_math_text/train-00001-of-00018.parquet"): put("HuggingFaceTB/cosmopedia", "apache-2.0", p, [])
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def j(self, o):
        b = json.dumps(o).encode(); self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        p = self.path.split("?")[0]
        for ds, (lic, paths) in DS.items():
            if p == "/api/datasets/" + ds: return self.j({"sha": "f" * 40, "cardData": {"license": lic}, "tags": [], "gated": False})
            if p.startswith("/api/datasets/" + ds + "/tree/"): return self.j([{"type": "file", "path": q, "size": os.path.getsize(FILES[(ds, q)])} for q in paths])
            pre = "/datasets/" + ds + "/resolve/"
            if p.startswith(pre):
                q = p[len(pre):].split("/", 1)[1].replace("%2F", "/"); body = open(FILES[(ds, q)], "rb").read(); rng = self.headers.get("Range"); a, b = 0, len(body) - 1
                if rng: x, y = rng.replace("bytes=", "").split("-"); a = int(x); b = min(int(y), len(body) - 1) if y else len(body) - 1
                self.send_response(206 if rng else 200)
                if rng: self.send_header("Content-Range", "bytes %d-%d/%d" % (a, b, len(body)))
                self.send_header("Content-Length", str(b - a + 1)); self.end_headers(); self.wfile.write(body[a:b + 1]); return
        self.send_response(404); self.end_headers()
class T(socketserver.ThreadingMixIn, http.server.HTTPServer): daemon_threads = True
s = T(("127.0.0.1", 0), H); open(D + "/hub.port", "w").write(str(s.server_address[1])); s.serve_forever()
PY
python3 $D/hub.py $D > $D/hub.log 2>&1 & HUB=$!
for i in $(seq 1 60); do [ -s $D/hub.port ] && break; sleep 0.5; done; export HF_ENDPOINT=http://127.0.0.1:$(cat $D/hub.port)
export HOME=$D/home SYNCZERO_SEED_TOKBYTES=1500000 SYNCZERO_SEED_VOCAB=400; jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
echo "== no terminal and nothing said: it does not start"
$T seed --new < /dev/null > $D/a.out 2>&1; rc=$?; grep -q "Not started" $D/a.out && [ ! -e $D/home/.synczero/node.conf ] && ok "the notice is shown, nothing is started (exit $rc)" || bad "no refusal: $(tail -3 $D/a.out)"
echo "== synczero seed --yes: everything by itself"
$T seed --yes --new --ram 512M --disk 3G --threads 2 --dir $D/seed --port 17900 --control-port 17901 --http-port 17902 > $D/seed.out 2>&1 & NP[1]=$!
for i in $(seq 1 180); do [ -s $D/seed/api.port ] && break; sleep 1; done
[ -s $D/seed/general.bpe ] && ok "a tokenizer was learned from the mix: $(head -c 60 $D/seed/general.bpe | head -1 | cut -c1-50)" || bad "no tokenizer: $(tail -6 $D/seed.out | cut -c1-160)"
grep -q "small model" $D/seed.out && ok "the shape was chosen from the memory: $(grep -m1 'small model' $D/seed.out | sed 's/.*-> //' | cut -c1-90)" || bad "no shape: $(grep -m1 'This computer' $D/seed.out | cut -c1-120)"
for s in wikipedia fineweb-edu cosmopedia-stories cosmopedia-textbooks cosmopedia-math; do grep -q "    $s: .* ok" $D/seed.out && ok "tokenizer text from $s" || bad "no tokenizer text from $s"; done
API=127.0.0.1:$(cat $D/seed/api.port); export SYNCZERO_OWNER_KEY=$D/seed/owner.key
[ "$(curl -s http://$API/status | jget "d['master']['control_port']")" = 17901 ] && ok "the fixed ports: control 17901" || bad "ports: $(curl -s http://$API/status | jget "d['master']['control_port']")"
[ "$(curl -s http://$API/status | jget "d['config']['d']")" = 256 ] && [ "$(curl -s http://$API/status | jget "d['config']['layers']")" = 6 ] && ok "the swarm has the chosen shape (d 256, 6 layers)" || bad "shape in the swarm"
[ -s $D/home/.synczero/node.conf ] && grep -qx -- "--feed" $D/home/.synczero/node.conf && ok "the settings are saved (with the feed): a plain synczero starts it again" || bad "no saved settings"
echo "== the node feeds the corpus by itself"
for i in $(seq 1 240); do [ "$(curl -s http://$API/status | jget "len(d['data']['sources'])")" -ge 5 ] 2>/dev/null && break; sleep 2; done
SRC=$($T data sources --master $API 2>&1); n=0; for ds in wikimedia/wikipedia HuggingFaceFW/fineweb-edu HuggingFaceTB/cosmopedia; do echo "$SRC" | grep -q "$ds" && n=$((n+1)); done
[ $n = 3 ] && ok "the corpus is made of all three datasets, with their licenses: $(echo "$SRC" | grep -c 'license') records" || bad "sources: $(echo "$SRC" | head -6)"
B=$(curl -s http://$API/status | jget "d['data']['bytes']"); [ "${B:-0}" -gt 100000 ] && ok "$B bytes of text in the swarm" || bad "corpus $B bytes: $(tail -3 $D/seed/feed.log 2>/dev/null | cut -c1-140)"
echo "== a plain start afterwards"
kill ${NP[1]}; sleep 4; for p in $(ps -eo pid,args | grep "[s]ynczero.* $D/seed" | awk '{print $1}'); do kill -9 $p 2>/dev/null; done; sleep 1; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; rm -f $D/seed/api.port
$T < /dev/null > $D/again.out 2>&1 & NP[2]=$!
for i in $(seq 1 240); do [ -s $D/seed/api.port ] && break; sleep 1; done; API=127.0.0.1:$(cat $D/seed/api.port 2>/dev/null)
for i in $(seq 1 240); do [ "$(curl -s -m 3 http://$API/status | jget "d['config']['d']")" = 256 ] && break; sleep 1; done
[ "$(curl -s http://$API/status | jget "d['config']['d']")" = 256 ] && ok "a plain synczero started the same swarm again (d 256), nothing asked" || bad "no restart: $(tail -3 $D/again.out | cut -c1-140)"
echo; [ $fail = 0 ] && echo "PASS: the seed sets itself up and feeds the corpus" || { echo "FAIL"; exit 1; }
