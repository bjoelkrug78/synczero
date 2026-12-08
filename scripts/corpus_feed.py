#!/usr/bin/env python3
"""Feed the swarm with text from Hugging Face, piece by piece, for as long as there is room - Wikipedia and FineWeb-Edu by default.

    scripts/corpus_feed.py                                   # both, in the ratio 1 : 3, for ever (stop it with Ctrl+C; run it again and it goes on where it stopped)
    scripts/corpus_feed.py --sources wikipedia --max-corpus 200G
    scripts/corpus_feed.py --dry-run                         # what there is, how big, and which license - nothing is fetched

Why a feeder (docs/DESIGN.md, "Where the training text comes from"): the whole of English Wikipedia is about 20 GB of text and FineWeb-Edu about 5 TB; no machine has that room at the start, and the swarm gets more room
as nodes join. So the text is not fetched as one download: the feeder reads a source in PIECES (default 256 MB of text: whole row groups of the parquet files, read over HTTP Range requests - nothing else is
downloaded), hands each piece to `synczero data add` (which stores it in the swarm, replicated, and records where it came from: `synczero data sources`), deletes the piece, and writes down how far it got
(--state). The two sources are interleaved by the ratio you give (--ratio wikipedia=1,fineweb-edu=3: by text bytes), so a standing run (`synczero dtrain --steps 0`, which picks up new corpus files by itself) sees
a mix at every moment. When the swarm has no room left it WAITS (--wait seconds, then tries again; --once exits instead) - add nodes or disk and it goes on. Wikipedia articles start with their title.

It runs on the OWNER's machine (it needs the owner's key for `data add`, and `pip install pyarrow`). Python 3.6 or later. Licenses: Wikipedia is CC BY-SA / GFDL (share-alike), FineWeb-Edu is ODC-By.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hf_fetch as hf  # noqa: E402

TOOL = "scripts/corpus_feed.py 1"
SOURCES = {
    # name: the dataset, which of its files (a regular expression on the path, in the order of the paths), the column with the title (put in front of the text) or None
    "wikipedia": {"dataset": "wikimedia/wikipedia", "pattern": r"^20231101\.en/train-.*\.parquet$", "title": "title"},
    "fineweb-edu": {"dataset": "HuggingFaceFW/fineweb-edu", "pattern": r"^data/CC-MAIN-.*\.parquet$", "title": None},
    "fineweb-edu-sample": {"dataset": "HuggingFaceFW/fineweb-edu", "pattern": r"^sample/10BT/.*\.parquet$", "title": None},
    # Cosmopedia (Apache-2.0): synthetic stories, textbooks and maths, written by a model for training - the variety the web text lacks
    "cosmopedia-stories": {"dataset": "HuggingFaceTB/cosmopedia", "pattern": r"^data/stories/.*\.parquet$", "title": None},
    "cosmopedia-textbooks": {"dataset": "HuggingFaceTB/cosmopedia", "pattern": r"^data/(khanacademy|openstax|stanford|wikihow)/.*\.parquet$", "title": None},
    "cosmopedia-math": {"dataset": "HuggingFaceTB/cosmopedia", "pattern": r"^data/auto_math_text/.*\.parquet$", "title": None},
}
NO_ROOM = ("no live node has room", "quota exceeded", "no room")


def swarm_corpus_info(args):
    """(how much text the swarm holds now, the limit the leader sets for it (0: none)) from the leader's status at --master; (None, 0) if it cannot be asked."""
    import urllib.request
    if not args.master:
        return None, 0
    try:
        with urllib.request.urlopen("http://%s/status" % args.master, timeout=10) as r:
            d = json.loads(r.read().decode())["data"]
            return int(d["bytes"]), int(d.get("corpus", {}).get("cap_bytes", 0))
    except Exception:
        return None, 0


def log(msg):
    sys.stderr.write("[feed %s] %s\n" % (time.strftime("%H:%M:%S"), msg))
    sys.stderr.flush()


def load_state(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"sources": {}, "total_bytes": 0, "pieces": 0}


def save_state(path, st):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f, indent=1)
    os.replace(tmp, path)


class Source:
    """One dataset's files in order, read a few row groups at a time; remembers (file, next row group)."""

    def __init__(self, hub, name, spec, st, pattern_override=None):
        self.hub, self.name, self.spec = hub, name, spec
        self.state = st["sources"].setdefault(name, {"file": 0, "rg": 0, "bytes": 0, "docs": 0, "pieces": 0})
        self.dataset = spec["dataset"]
        self.info = hub.info(self.dataset, "main")
        pat = re.compile(pattern_override or spec["pattern"])
        self.files = sorted([f for f in hub.files(self.dataset, "main") if pat.search(f["path"])], key=lambda f: f["path"])
        self.pf, self.pf_index = None, -1

    def done(self):
        return self.state["file"] >= len(self.files)

    def _open(self, i):
        import pyarrow.parquet as pq
        if self.pf_index != i:
            f = self.files[i]
            url = self.hub.file_url(self.dataset, self.info["sha"] or "main", f["path"])
            self.pf = pq.ParquetFile(hf.HttpFile(self.hub, url, f.get("size", 0)))
            self.pf_index = i
        return self.pf

    def piece(self, out_dir, max_bytes, text_column="text"):
        """Write the next piece (whole row groups, until max_bytes) into out_dir; returns the provenance record, or None when the source is used up."""
        if self.done():
            return None
        os.makedirs(out_dir, exist_ok=True)
        files_rec, total, ndocs = [], 0, 0
        while total < max_bytes and not self.done():
            i, rg = self.state["file"], self.state["rg"]
            pf = self._open(i)
            path = self.files[i]["path"]
            title = self.spec.get("title")
            cols = [text_column] + ([title] if title and title in pf.schema.names else [])
            if text_column not in pf.schema.names:
                hf.die("%s has no column %r (it has %s)" % (path, text_column, ", ".join(pf.schema.names)))
            if rg >= pf.num_row_groups:
                self.state["file"], self.state["rg"] = i + 1, 0
                continue
            tbl = pf.read_row_group(rg, columns=cols)
            texts = tbl.column(0).to_pylist()
            titles = tbl.column(1).to_pylist() if len(cols) > 1 else [None] * len(texts)
            name = "%s-%05d-rg%05d.txt" % (self.name, i, rg)
            nb = nd = 0
            with open(os.path.join(out_dir, name), "wb") as out:
                for t, ti in zip(texts, titles):
                    if not t:
                        continue
                    doc = ((ti.strip() + "\n\n") if ti else "") + t.strip("\n")
                    b = (doc + "\n" + hf.SEPARATOR + "\n").encode("utf-8")
                    out.write(b)
                    nb += len(b)
                    nd += 1
            files_rec.append({"name": name, "source_path": path, "row_group": rg, "text_bytes": nb, "documents": nd, "sha256": hf.sha256_file(os.path.join(out_dir, name))})
            total += nb
            ndocs += nd
            self.state["rg"] = rg + 1
            if self.state["rg"] >= pf.num_row_groups:
                self.state["file"], self.state["rg"] = i + 1, 0
        if not files_rec:
            return None
        return {"kind": "huggingface", "dataset": self.dataset, "revision": self.info["sha"] or "main", "license": self.info["license"], "url": "%s/datasets/%s" % (self.hub.endpoint, self.dataset),
                "files": files_rec, "text_bytes": total, "documents": ndocs, "partial": True, "fetched": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tool": TOOL}


def ingest(args, piece_dir):
    """`synczero data add`; returns (ok, output)."""
    cmd = [args.synczero, "data", "add", piece_dir, "--chunk", args.chunk]
    if args.master:
        cmd += ["--master", args.master]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    return p.returncode == 0, p.stdout


def run(args):
    hub = hf.Hub(args.endpoint, args.token)
    names = [s for s in args.sources.split(",") if s]
    ratio = {n: 1.0 for n in names}
    for kv in (args.ratio or "").split(","):
        if "=" in kv:
            k, v = kv.split("=", 1)
            ratio[k.strip()] = float(v)
    for n in names:
        if n not in SOURCES:
            hf.die("unknown source %r (known: %s)" % (n, ", ".join(sorted(SOURCES))))
    st = load_state(args.state)
    overrides = {"wikipedia": args.wiki_pattern, "fineweb-edu": args.fineweb_pattern, "fineweb-edu-sample": args.fineweb_pattern}
    srcs = {n: Source(hub, n, SOURCES[n], st, overrides.get(n)) for n in names}
    for n, s in srcs.items():
        tot = sum(f.get("size", 0) for f in s.files)
        print("%-18s %s  license %s  %d files, %s as parquet; at: file %d, row group %d, %s of text fed so far" % (n, s.dataset, s.info["license"] or "NOT STATED", len(s.files), hf.human(tot), s.state["file"], s.state["rg"], hf.human(s.state["bytes"])))
        if s.info["license"] and any(x in s.info["license"].lower() for x in hf.SHARE_ALIKE):
            print("%-18s ^ a share-alike license: its terms may reach what is made from the text (a trained model); the owner decides what to publish" % "")
    if args.dry_run:
        return 0
    max_corpus = hf.size_arg(args.max_corpus) if args.max_corpus else 0
    piece_bytes = hf.size_arg(args.piece)
    work = args.work or os.path.join(os.path.dirname(os.path.abspath(args.state)), "feed-work")
    pieces_done = 0
    while True:
        live = [n for n in names if not srcs[n].done()]
        if not live:
            log("every source is used up: %s fed in all" % hf.human(st["total_bytes"]))
            return 0
        if max_corpus and st["total_bytes"] >= max_corpus:
            log("the corpus limit is reached: %s fed in all" % hf.human(st["total_bytes"]))
            return 0
        if args.pieces and pieces_done >= args.pieces:
            return 0
        if args.max_swarm_corpus:
            have, leader_cap = swarm_corpus_info(args)
            swarm_cap = leader_cap if args.max_swarm_corpus == "auto" else hf.size_arg(args.max_swarm_corpus)
            if swarm_cap and have is not None and have >= swarm_cap:
                log("the corpus in the swarm is at its limit (%s of %s): not feeding" % (hf.human(have), hf.human(swarm_cap)))
                if args.once or args.wait <= 0:
                    return 2
                time.sleep(args.wait)
                continue
        n = min(live, key=lambda k: srcs[k].state["bytes"] / max(1e-9, ratio[k]))   # the source that is furthest behind its share
        s = srcs[n]
        before = dict(s.state)
        shutil.rmtree(work, ignore_errors=True)
        piece_dir = os.path.join(work, n)
        rec = s.piece(piece_dir, piece_bytes, args.text_column)
        if rec is None:
            continue
        with open(os.path.join(piece_dir, ".source.json"), "w") as f:
            json.dump(rec, f, indent=1)
        while True:
            ok, out = ingest(args, piece_dir)
            if ok:
                break
            if any(m in out for m in NO_ROOM):
                log("the swarm has no room for %s more: %s" % (hf.human(rec["text_bytes"]), out.strip().splitlines()[-1][:120] if out.strip() else ""))
                if args.once or args.wait <= 0:
                    s.state.update(before)     # (this piece was not stored: the next run reads it again)
                    save_state(args.state, st)
                    shutil.rmtree(work, ignore_errors=True)
                    return 2
                time.sleep(args.wait)
                continue
            s.state.update(before)
            save_state(args.state, st)
            hf.die("synczero data add failed: %s" % out.strip()[-400:])
        s.state["bytes"] += rec["text_bytes"]
        s.state["docs"] += rec["documents"]
        s.state["pieces"] += 1
        st["total_bytes"] += rec["text_bytes"]
        st["pieces"] += 1
        save_state(args.state, st)
        shutil.rmtree(work, ignore_errors=True)
        pieces_done += 1
        log("%s: %s fed (%s documents) from %s; in all %s (%s)" % (n, hf.human(rec["text_bytes"]), format(rec["documents"], ","), rec["files"][0]["source_path"], hf.human(st["total_bytes"]),
                                                                    ", ".join("%s %s" % (k, hf.human(srcs[k].state["bytes"])) for k in names)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", default="wikipedia,fineweb-edu", help="comma separated: %s (default wikipedia,fineweb-edu)" % ", ".join(sorted(SOURCES)))
    ap.add_argument("--ratio", default="wikipedia=1,fineweb-edu=3", help="how much of each, by text bytes (default wikipedia=1,fineweb-edu=3)")
    ap.add_argument("--piece", default="256M", help="size of the text handed to the swarm at once (whole row groups: a piece can be a little bigger; default 256M)")
    ap.add_argument("--max-corpus", default="", help="stop when this much text has been fed in all (e.g. 500G; default: no limit)")
    ap.add_argument("--state", default=os.path.expanduser("~/.synczero/feed.json"), help="where it writes down how far it got (default ~/.synczero/feed.json)")
    ap.add_argument("--work", default="", help="a directory for the piece that is being fed (default: next to --state)")
    ap.add_argument("--synczero", default=os.environ.get("SYNCZERO", "synczero"), help="the synczero program (default: synczero, or $SYNCZERO)")
    ap.add_argument("--master", default="", help="HOST:PORT of the swarm's API, if it is not found by itself")
    ap.add_argument("--chunk", default="4M", help="chunk size of the corpus (default 4M)")
    ap.add_argument("--wait", type=int, default=600, help="seconds to wait when the swarm has no room, then try again (0: stop instead; default 600)")
    ap.add_argument("--max-swarm-corpus", default="", help="do not feed while the corpus IN THE SWARM (everything in it, whoever put it there) is at least this big (e.g. 20G, or 'auto': the limit the leader sets, `synczero ctl corpus`); it waits like for room (--wait), or stops with exit code 2 (--once). Default: no limit")
    ap.add_argument("--once", action="store_true", help="stop (exit code 2) when the swarm has no room, instead of waiting")
    ap.add_argument("--pieces", type=int, default=0, help="stop after this many pieces (default: go on)")
    ap.add_argument("--dry-run", action="store_true", help="only show the sources, their sizes and licenses")
    ap.add_argument("--wiki-pattern", default="", help="regular expression on the paths of the Wikipedia files (default: the English dump)")
    ap.add_argument("--fineweb-pattern", default="", help="regular expression on the paths of the FineWeb-Edu files (default: all of data/; the sample/10BT file set is fineweb-edu-sample)")
    ap.add_argument("--text-column", default="text")
    ap.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"))
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN", ""))
    args = ap.parse_args()
    try:
        return run(args)
    except KeyboardInterrupt:
        log("stopped; run it again to go on where it stopped")
        return 130


if __name__ == "__main__":
    sys.exit(main())
