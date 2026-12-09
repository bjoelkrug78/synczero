// synczero CLI:  init | status | train | sample | serve
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include "os.hpp"
#include "beacon.hpp"
#include "master.hpp"
#include "server.hpp"
#include <iostream>
#include "auth.hpp"
#include "checkpoint.hpp"
#include "client.hpp"
#include "crypto.hpp"
#include "dtrain.hpp"
#include "backup.hpp"
#include "bpe.hpp"
#include "grow.hpp"
#include "islands.hpp"
#include "webdoor.hpp"
#include "aggregator.hpp"
#include "expert_profile.hpp"
#include "seeds.hpp"
#include "seedup.hpp"
#include "intent.hpp"
#include "numerics.hpp"
#include "signals.hpp"
#include "train.hpp"
#include "worker.hpp"
#include "logrotate.hpp"

using namespace swarm;
static std::vector<std::string> A;
static std::string opt(const char* k, const char* def) { for (size_t i = 0; i + 1 < A.size(); i++) if (A[i] == k) return A[i + 1]; return def; }
static std::string opt(const char* k, const std::string& def) { return opt(k, def.c_str()); }
static int arch_opt() {   // --arch classic|llama (0|1): the block architecture of a new swarm
  const std::string a = opt("--arch", "classic"); if (a == "classic" || a == "0") return 0; if (a == "llama" || a == "1") return 1;
  fprintf(stderr, "--arch: classic (learned positions, GELU) or llama (rotary positions, SwiGLU), not '%s'\n", a.c_str()); exit(2);
}
static double optd(const char* k, double def) { return atof(opt(k, std::to_string(def).c_str()).c_str()); }
static void apply_arch(Config& c) {   // --arch and --kv-heads of a new swarm (they cannot be changed afterwards)
  c.arch = arch_opt(); const int kv = (int)optd("--kv-heads", 0);
  bool given_ff = false; for (auto& a : A) if (a == "--ff") given_ff = true;
  if (c.llama() && !given_ff) c.ff = ((8 * c.d / 3) + 31) / 32 * 32;   // SwiGLU has three MLP matrices: 8/3 d gives the parameters of the classic 4 d
  if (c.heads <= 0 || c.d % c.heads) { fprintf(stderr, "--d %d is not a multiple of --heads %d\n", c.d, c.heads); exit(2); }
  if (c.llama() && (c.d / c.heads) % 2) { fprintf(stderr, "--arch llama needs an even head size (d / heads = %d): rotary positions rotate pairs\n", c.d / c.heads); exit(2); }
  if (kv > 0) {
    if (!c.llama()) { fprintf(stderr, "--kv-heads (grouped-query attention) needs --arch llama\n"); exit(2); }
    if (kv > c.heads || c.heads % kv) { fprintf(stderr, "--kv-heads %d must divide --heads %d (each key/value head serves heads / kv-heads query heads)\n", kv, c.heads); exit(2); }
    c.kvh = kv == c.heads ? 0 : kv;
  }
  const int ex = (int)optd("--experts", 0), tk = (int)optd("--topk", 2);   // a mixture of experts: every block's MLP is --experts parallel MLPs, each token uses the best --topk (docs/DESIGN.md, "Mixture of experts")
  if (ex > 0) { if (ex < 2 || ex > 256 || tk < 1 || tk > ex) { fprintf(stderr, "--experts N (2..256) and --topk K (1..N, default 2)\n"); exit(2); } c.experts = ex; c.topk = tk; }
  const int eg = (int)optd("--expert-group", 0);   // experts per GROUP SHARD: every block's experts are spread over shards of their own (placed on any node), a chain passes a block's record from shard to shard (docs/DESIGN.md)
  if (eg > 0) { if (ex < 2 || eg >= ex) { fprintf(stderr, "--expert-group G (1..experts-1) needs --experts N\n"); exit(2); } c.egroup = eg; }
}
static std::string arch_args(const Config& c) {   // for the `node --new` line that describes a shape
  std::string r = c.llama() ? std::string(" --arch llama") + (c.kvh > 0 && c.kvh != c.heads ? " --kv-heads " + std::to_string(c.kvh) : std::string()) : std::string();
  if (c.moe()) r += " --experts " + std::to_string(c.experts) + " --topk " + std::to_string(c.topk) + (c.egroup > 0 ? " --expert-group " + std::to_string(c.egroup) : std::string()); return r;
}
static bool has_flag(const char* f) { for (auto& a : A) if (a == f) return true; return false; }
static std::string resolve_http(const std::string& given);   // (below: the leader's API address, from any node's, or found on the network)

static size_t parse_size(const std::string& t) {
  double v = atof(t.c_str()); char u = t.empty() ? 0 : toupper(t.back());
  return (size_t)(v * (u == 'T' ? 1e12 : u == 'G' ? 1e9 : u == 'M' ? 1e6 : u == 'K' ? 1e3 : 1));
}
static std::string hs(double b) { const char* u[] = {"B", "KB", "MB", "GB", "TB"}; int i = 0; while (b >= 1000 && i < 4) { b /= 1000; i++; } char buf[32]; snprintf(buf, 32, i ? "%.1f %s" : "%.0f %s", b, u[i]); return buf; }
using net::http_call;

// ---- a model with a tokenizer (src/bpe.hpp): its file, tokenizer.bpe, lives in the model directory; without one the model is byte-level ----
static std::string tokenizer_file(const std::string& dir) { return dir + "/tokenizer.bpe"; }
// `--tokenizer FILE` for a new swarm: the model's vocabulary is the tokenizer's; returns the file's text (kept next to the swarm's state), or "" for a byte-level model.
static std::string tokenizer_option(Config& c) {
  const std::string f = opt("--tokenizer", ""); if (f.empty()) return "";
  std::ifstream in(f, std::ios::binary); std::string txt((std::istreambuf_iterator<char>(in)), {}); bpe::Tokenizer tk;
  if (!in || !bpe::Tokenizer::parse(txt, tk)) throw std::runtime_error(f + " is not a tokenizer file (synczero tokenizer train ... makes one)");
  c.vocab = tk.vocab(); return txt;
}
static std::unique_ptr<bpe::Tokenizer> load_tokenizer(const std::string& path, bool must = false) {
  std::ifstream in(path, std::ios::binary); std::string txt((std::istreambuf_iterator<char>(in)), {}); auto tk = std::make_unique<bpe::Tokenizer>();
  if (in && bpe::Tokenizer::parse(txt, *tk)) return tk;
  if (must) throw std::runtime_error(path + " is not a tokenizer file (synczero tokenizer train ... makes one)");
  return nullptr;
}


// ---- pausing the swarm's own training while the model is copied or replaced ---------------------------------------------------------------------------------------------------
// A swarm with an owner trains by itself (docs/DESIGN.md, "A living model that hibernates"). A copy of the model must be taken - and a model pushed or restored must be put - while the weights
// are not changing, so these commands switch the intent off, wait until the trainer has ended with its final snapshot and the model is back to its live version, and switch it on again at the end.
struct TrainPause {
  std::string http, args; bool paused = false;
  bool pause(bool allow_unpaused, std::string& err) {
    Json st = Json::parse(http_call(http, "GET", "/status")); const Json& lf = st.get("life");
    if (lf.is_null()) return true;   // (a leader that knows nothing of it)
    if (lf.get("training").s == "manual") { err = "a trainer started by hand is running: stop it first (its run changes the model while this command works on it)"; return false; }
    if (lf.get("train_intent").b) {
     try { Json r = Json::parse(auth::admin_call(http, "/admin/intent", "{\"on\":false}")); if (!r.get("ok").b) throw std::runtime_error(r.get("message").s); paused = true; args = lf.get("train_args").s; fprintf(stderr, "the swarm's own training is paused while this runs (it goes on afterwards)\n"); }
     catch (std::exception& e) {
      if (allow_unpaused) return true;
      err = std::string("the swarm trains by itself and the model must not change while this command works on it: pausing that needs the owner's key (") + e.what() + "). Run `synczero ctl train off` first, or give --no-pause to go on anyway (it fails if the model changes meanwhile)"; return false; }
    }
    for (int i = 0; i < 360; i++) {   // (also when it was already switched off a moment ago: its trainer may still be writing its final snapshot)
      Json s2 = Json::parse(http_call(http, "GET", "/status"));
      if (!s2.get("training").get("active").b && s2.get("serving").get("mode").s == "live") return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
    err = "the swarm's trainer did not stop within three minutes"; return false;
  }
  void resume() { if (!paused) return; paused = false; try { auth::admin_call(http, "/admin/intent", Json::object().set("on", true).set("args", args).dump()); fprintf(stderr, "the swarm trains by itself again\n"); } catch (std::exception& e) { fprintf(stderr, "could not switch the swarm's training back on (%s): synczero ctl train on %s\n", e.what(), args.c_str()); } }
  ~TrainPause() { resume(); }
};

// Chunks of the corpus into the swarm (what `data add` does for the text it cuts, and what restore does for the chunks of a backup): a place named by the leader, the bytes with the owner's lease, a commit in batches.
struct ChunkUploader {
  std::string http; std::vector<Json> batch; size_t total = 0, n = 0; std::string first, last;
  void commit() { if (batch.empty()) return; Json arr = Json::array(); for (auto& e : batch) arr.push(e); Json b = Json::object(); b.set("shards", arr); batch.clear();
    Json r = Json::parse(auth::admin_call(http, "/admin/data/commit", b.dump())); if (!r.get("ok").b) throw std::runtime_error("the leader refused the chunks: " + r.get("message").s); }
  void upload(const std::string& part) {
    Json pl = Json::parse(auth::admin_call(http, "/admin/data/place", "{\"bytes\":" + std::to_string(part.size()) + "}")); if (!pl.get("ok").b) throw std::runtime_error(pl.get("message").s.empty() ? "no node to store the chunk" : pl.get("message").s);
    const std::string name = pl.get("name").s, hash = data::content_hash(part);
    auto r = net::rpc(pl.get("host").s, (int)pl.get("port").num(), auth::lease_prefix() + "TDPUT " + name + " " + hash, &part, 2000, 120000);
    if (!r.ok) throw std::runtime_error("storing " + name + " on node " + net::disp(pl.get("node").s) + " failed: " + r.line.substr(0, 100) + (r.line.find("forbidden") != std::string::npos ? " (the owner's key is needed)" : ""));
    batch.push_back(Json::object().set("name", name).set("size", part.size()).set("hash", hash)); if (first.empty()) first = name; last = name; total += part.size(); n++;
    if (batch.size() >= 16) commit();
    if (n % 25 == 0) fprintf(stderr, "  %zu chunks, %s stored\n", n, hs((double)total).c_str());
  }
};

// ---- backups to drives you can unplug: synczero backup DRIVE... | restore DRIVE... | backup --verify DRIVE... | backup --info DRIVE...  (docs/DESIGN.md, "Backups to drives you can unplug") ----------------
static std::vector<std::string> positional_args(size_t from) {
  static const std::set<std::string> valued = {"--name", "--max-volume-bytes", "--master", "--owner-key"};
  std::vector<std::string> v; for (size_t i = from; i < A.size(); i++) { if (A[i].rfind("--", 0) == 0) { if (valued.count(A[i])) i++; continue; } v.push_back(A[i]); }
  return v;
}
static std::string volume_dir(const std::string& drive, const std::string& name) { return std::filesystem::exists(drive + "/volume.txt") ? drive : drive + "/" + name; }   // (a volume directory itself, or the drive it is on)
static int cmd_backup() {
  const std::string name = opt("--name", "synczero-backup"); const std::vector<std::string> drives = positional_args(1);
  if (has_flag("--verify") || has_flag("--info")) {
    if (drives.empty()) { fprintf(stderr, "usage: synczero backup --verify DRIVE... | --info DRIVE...   (the drives, or the directories with a volume.txt, of a backup)\n"); return 2; }
    std::vector<std::string> vd; for (auto& d : drives) vd.push_back(volume_dir(d, name));
    const bool hashes = has_flag("--verify"); backup::Check c = backup::check(vd, hashes, [](const std::string& s) { printf("  %s\n", s.c_str()); });
    if (c.id.empty()) { for (auto& p : c.problems) fprintf(stderr, "  %s\n", p.c_str()); return 1; }
    std::istringstream cs(c.h.config); Config cf; cs >> cf.vocab >> cf.d >> cf.layers >> cf.heads >> cf.ctx >> FfTok{cf};
    char when[40] = ""; time_t t = (time_t)c.h.created; struct tm tmv; if (os::local_time(t, &tmv)) strftime(when, sizeof when, "%Y-%m-%d %H:%M", &tmv);
    printf("backup %s of swarm %.8s, made %s: model d=%d, %d layers, %d heads, context %d, ff %d (%zu parameters), version %ld, optimizer step %ld%s%s\n", c.id.c_str(), c.h.swarm_id.c_str(), when, cf.d, cf.layers, cf.heads, cf.ctx, cf.ff, count_params(cf), c.h.version, c.h.step,
           c.h.weights_only ? ", weights only" : ", with the Adam state", c.h.corpus ? ", with the corpus" : "");
    printf("  %d volume(s), %zu files, %s%s\n", c.volumes ? c.volumes : (int)vd.size(), c.items, hs((double)c.bytes).c_str(), c.complete ? " - COMPLETE" : "");
    for (auto& p : c.problems) printf("  PROBLEM: %s\n", p.c_str());
    if (c.complete) printf("  into a swarm of this shape: synczero node --new --d %d --layers %d --heads %d --ctx %d --ff %d%s ... and then synczero restore %s\n", cf.d, cf.layers, cf.heads, cf.ctx, cf.ff, arch_args(cf).c_str(), drives[0].c_str());
    return c.complete ? 0 : 1;
  }
  if (drives.empty()) { fprintf(stderr, "usage: synczero backup DRIVE [DRIVE...] [--max-volume-bytes N] [--corpus] [--weights-only] [--name DIR] [--master HOST:PORT]\n  DRIVE: a directory on a drive you can unplug (more of them if the model does not fit on one: the backup goes on on the next)\n"); return 2; }
  const size_t maxv = parse_size(opt("--max-volume-bytes", "0")); const bool weights_only = has_flag("--weights-only"), corpus = has_flag("--corpus");
  for (auto& d : drives) { std::error_code ec; if (!std::filesystem::is_directory(d, ec)) { fprintf(stderr, "%s is not a directory (is the drive connected?)\n", d.c_str()); return 1; }
    if (std::filesystem::exists(d + "/" + name + "/volume.txt", ec)) { fprintf(stderr, "%s/%s already holds a finished backup volume: choose another drive, or another --name\n", d.c_str(), name.c_str()); return 1; } }   // (before anything is paused or copied)
  const std::string http = resolve_http(opt("--master", ""));
  std::string err; TrainPause tp; tp.http = http; if (!tp.pause(has_flag("--no-pause"), err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
  Json st = Json::parse(http_call(http, "GET", "/status")); const Json& cj = st.get("config"); if (cj.is_null()) throw std::runtime_error("the leader did not report a model config");
  Config c; c.vocab = (int)cj.get("vocab").num(); c.d = (int)cj.get("d").num(); c.layers = (int)cj.get("layers").num(); c.heads = (int)cj.get("heads").num(); c.ctx = (int)cj.get("ctx").num(); c.ff = (int)cj.get("ff").num(); c.arch = (int)cj.get("arch").num(0); c.kvh = (int)cj.get("kv_heads").num(0); c.experts = (int)cj.get("experts").num(0); c.topk = (int)cj.get("topk").num(0); c.egroup = (int)cj.get("egroup").num(0); if (c.kvh == c.heads) c.kvh = 0;
  if (st.get("health").s == "red") throw std::runtime_error("the model is not complete (health RED): wake the swarm first - start more nodes");
  backup::Header h; h.id = net::random_id().substr(0, 16); h.swarm_id = st.get("master").get("swarm_id").s; h.created = (long)time(nullptr); h.replication = (int)st.get("replication").num(2); h.weights_only = weights_only; h.corpus = corpus;
  h.config = std::to_string(c.vocab) + " " + std::to_string(c.d) + " " + std::to_string(c.layers) + " " + std::to_string(c.heads) + " " + std::to_string(c.ctx) + " " + ffs(c);
  std::vector<std::string> given; for (auto& d : drives) given.push_back(d);
  backup::Writer w(h, name, given, maxv, [&](int n) -> std::string {   // the volume is full: ask for the next drive (when there is somebody to ask)
    if (!os::is_tty(0)) return ""; fprintf(stderr, "\nvolume %d is full. Connect the next drive and type its directory (q to stop): ", n - 1); fflush(stderr);
    std::string l; if (!std::getline(std::cin, l) || l == "q" || l.empty()) return ""; return l; });
  std::map<std::string, std::pair<std::string, int>> addr;   // alive nodes
  for (auto& n : st.get("nodes").a) if (n.get("state").s == "alive") { const std::string a = n.get("address").s; const auto p = a.rfind(':'); addr[n.get("name").s] = {a.substr(0, p), atoi(a.c_str() + p + 1)}; }
  long version = -1, step = -1; size_t shard_bytes = 0; int nshards = 0;
  for (auto& s : st.get("shards").a) {
    const std::string shard = s.get("name").s; net::Reply r; bool got = false;
    for (auto& cp : s.get("copies").a) { auto it = addr.find(cp.get("node").s); if (it == addr.end() || !cp.get("fresh").b) continue;
      r = net::rpc(it->second.first, it->second.second, "GET " + shard, nullptr, 2000, 300000); if (r.ok) { got = true; break; } }
    if (!got) throw std::runtime_error("no live fresh copy of shard " + shard);
    const long v = atol(r.line.c_str() + 3); if (version < 0) version = v; else if (v != version) throw std::runtime_error("shard " + shard + " is at version " + std::to_string(v) + " but others are at " + std::to_string(version) + ": the model changed while it was copied (pause its training: synczero ctl train off)");
    std::string wimg, oimg; split_bundle(r.payload, wimg, oimg);
    if (nshards == 0) { long s0 = -1; if (!weights_only && oimg.size() >= 16 && memcmp(oimg.data(), "SWOPT001", 8) == 0) { uint64_t sv = 0; memcpy(&sv, oimg.data() + 8, 8); s0 = (long)sv; } w.set_model(version, s0); }
    if (!w.put("shard", shard + ".bin", wimg, err)) throw std::runtime_error(err);
    if (!weights_only && !oimg.empty()) { if (!w.put("shard", shard + ".opt", oimg, err)) throw std::runtime_error(err); if (oimg.size() >= 16 && memcmp(oimg.data(), "SWOPT001", 8) == 0) { uint64_t sv = 0; memcpy(&sv, oimg.data() + 8, 8); step = std::max<long>(step, (long)sv); } }
    shard_bytes += wimg.size() + (weights_only ? 0 : oimg.size()); nshards++; fprintf(stderr, "  %-5s %9s\n", shard.c_str(), hs((double)(wimg.size() + (weights_only ? 0 : oimg.size()))).c_str());
  }
  if (!st.get("master").get("tokenizer").is_null()) { const std::string txt = http_call(http, "GET", "/tokenizer"); if (!w.put("meta", "tokenizer.bpe", txt, err)) throw std::runtime_error(err); }   // (a model that reads tokens is useless without it)
  size_t chunks = 0, chunk_bytes = 0;
  if (corpus) {
    Json m = Json::parse(http_call(http, "GET", "/data/manifest")); const auto& sh = m.get("shards").a;
    for (size_t i = 0; i < sh.size(); i += 64) {
      Json req = Json::object(), names = Json::array(); for (size_t j = i; j < std::min(sh.size(), i + 64); j++) names.push(sh[j].a[0].s); req.set("names", names);
      Json hh = Json::parse(http_call(http, "POST", "/data/holders", req.dump()));
      for (size_t j = i; j < std::min(sh.size(), i + 64); j++) {
        data::Segment sg; sg.shard = sh[j].a[0].s; sg.off = 0; sg.len = (size_t)sh[j].a[1].num(); for (auto& x : hh.get(sg.shard).a) sg.holders.push_back(x.s);
        std::string bytes, e2; if (!data::fetch_segment(sg, nullptr, bytes, e2)) throw std::runtime_error(e2);
        if (data::content_hash(bytes) != sh[j].a[2].s) throw std::runtime_error("chunk " + sg.shard + " is damaged: its hash does not match the manifest");
        if (!w.put("data", sg.shard, bytes, err)) throw std::runtime_error(err);
        chunks++; chunk_bytes += bytes.size(); if (chunks % 25 == 0) fprintf(stderr, "  %zu chunks, %s\n", chunks, hs((double)chunk_bytes).c_str());
      }
    }
    { Json st0 = Json::parse(http_call(http, "GET", "/status")); const auto& srcs = st0.get("data").get("sources").a;   // where the corpus came from goes with it
      if (!srcs.empty()) { Json arr = Json::array(); for (auto& x : srcs) arr.push(x); if (!w.put("meta", "sources.json", arr.dump(), err)) throw std::runtime_error(err); } }
  }
  { Json s2 = Json::parse(http_call(http, "GET", "/status")); for (auto& s : s2.get("shards").a) if ((long)s.get("version").num() != version) throw std::runtime_error("the model changed while it was copied (shard " + s.get("name").s + " is at version " + std::to_string((long)s.get("version").num()) + ", the copy is of version " + std::to_string(version) + "): try again with the swarm's training paused (synczero ctl train off)"); }
  if (!w.finish(err)) throw std::runtime_error(err);
  printf("backup %s done: version %ld, optimizer step %ld, %d shards (%s)%s on %zu volume(s):\n", h.id.c_str(), version, step, nshards, hs((double)shard_bytes).c_str(), corpus ? (", corpus " + std::to_string(chunks) + " chunks (" + hs((double)chunk_bytes) + ")").c_str() : "", w.volume_dirs().size());
  for (auto& d : w.volume_dirs()) printf("  %s\n", d.c_str());
  printf("check it with: synczero backup --verify %s\n", drives[0].c_str());
  return 0;
}


// synczero restore DRIVE...: put a backup back into a running swarm of the same shape - the weights AND the Adam state, so training goes on exactly where the backup was taken - and the corpus, if the backup has one and the swarm has none.
static int cmd_restore() {
  const std::string name = opt("--name", "synczero-backup"); const std::vector<std::string> drives = positional_args(1);
  if (drives.empty()) { fprintf(stderr, "usage: synczero restore DRIVE... [--no-corpus] [--weights-only] [--master HOST:PORT]   (every drive of the backup: synczero backup --info DRIVE says what it is)\n"); return 2; }
  std::vector<std::string> vd; for (auto& d : drives) vd.push_back(volume_dir(d, name));
  backup::Check c = backup::check(vd, true, [](const std::string& s) { printf("  %s\n", s.c_str()); });
  if (!c.complete) { for (auto& p : c.problems) fprintf(stderr, "  PROBLEM: %s\n", p.c_str()); fprintf(stderr, "this is not the whole backup (or it is damaged): give every drive of it\n"); return 1; }
  std::istringstream cs(c.h.config); Config bc; cs >> bc.vocab >> bc.d >> bc.layers >> bc.heads >> bc.ctx >> FfTok{bc};
  const std::string http = resolve_http(opt("--master", "")); Json st = Json::parse(http_call(http, "GET", "/status")); const Json& cj = st.get("config");
  if (cj.is_null()) throw std::runtime_error("the leader did not report a model config");
  if ((int)cj.get("vocab").num() != bc.vocab || (int)cj.get("d").num() != bc.d || (int)cj.get("layers").num() != bc.layers || (int)cj.get("heads").num() != bc.heads || (int)cj.get("ctx").num() != bc.ctx || (int)cj.get("ff").num() != bc.ff || (int)cj.get("arch").num(0) != bc.arch || (int)cj.get("experts").num(0) != bc.experts || (int)cj.get("egroup").num(0) != bc.egroup || (cj.get("kv_heads").num(0) != 0 && (int)cj.get("kv_heads").num(0) != bc.kv_heads())) {
    fprintf(stderr, "the swarm's model has another shape than the backup's (swarm %s; backup d=%d layers=%d heads=%d ctx=%d ff=%d).\nA swarm of the backup's shape: synczero node --new --d %d --layers %d --heads %d --ctx %d --ff %d%s ...\n", cj.dump().c_str(), bc.d, bc.layers, bc.heads, bc.ctx, bc.ff, bc.d, bc.layers, bc.heads, bc.ctx, bc.ff, arch_args(bc).c_str()); return 1; }
  { std::string bt; for (auto& m : c.manifest) if (m.kind == "meta" && m.name == "tokenizer.bpe") { auto f = c.files.find("meta/tokenizer.bpe"); if (f != c.files.end()) backup::read_file(f->second, bt); }
    bpe::Tokenizer btk; const std::string have = !bt.empty() && bpe::Tokenizer::parse(bt, btk) ? btk.hash() : "", want = st.get("master").get("tokenizer").is_null() ? "" : st.get("master").get("tokenizer").get("hash").s;
    if (have != want) {
      std::string msg = std::string("the backup ") + (have.empty() ? std::string("has no tokenizer") : "has the tokenizer " + have.substr(0, 16)) + " and the swarm " + (want.empty() ? std::string("has none") : "has " + want.substr(0, 16)) + ": a model reads the tokens it was trained on.";
      if (!have.empty()) msg += "\nA swarm with the backup's tokenizer: synczero node --new ... --tokenizer FILE, where FILE is meta/tokenizer.bpe inside the backup's directory (" + volume_dir(drives[0], name) + ").";
      fprintf(stderr, "%s\n", msg.c_str()); return 1; } }
  std::string err; TrainPause tp; tp.http = http; if (!tp.pause(has_flag("--no-pause"), err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
  std::map<std::string, std::pair<std::string, int>> addr; for (auto& n : st.get("nodes").a) if (n.get("state").s == "alive") { const std::string a = n.get("address").s; const auto p = a.rfind(':'); addr[n.get("name").s] = {a.substr(0, p), atoi(a.c_str() + p + 1)}; }
  long newv = 0; for (auto& s : st.get("shards").a) newv = std::max<long>(newv, (long)s.get("version").num()); newv++;
  const bool weights_only = has_flag("--weights-only") || c.h.weights_only;
  printf("restoring backup %s (version %ld, optimizer step %ld%s) as version %ld on %zu alive nodes\n", c.id.c_str(), c.h.version, c.h.step, weights_only ? ", weights only: Adam starts fresh" : "", newv, addr.size());
  auth::admin_call(http, "/admin/maintenance", "{\"on\":true}");
  size_t bytes = 0; int copies = 0;
  for (auto& s : st.get("shards").a) {
    const std::string shard = s.get("name").s; std::string wimg, oimg;
    auto fw = c.files.find("shard/" + shard + ".bin"); if (fw == c.files.end() || !backup::read_file(fw->second, wimg)) throw std::runtime_error("the backup has no weights for shard " + shard + " (model left in maintenance mode)");
    if (!weights_only) { auto fo = c.files.find("shard/" + shard + ".opt"); if (fo != c.files.end()) backup::read_file(fo->second, oimg); }
    const std::string img = oimg.empty() ? wimg : make_bundle(wimg, oimg); int ok = 0;
    for (auto& cp : s.get("copies").a) { auto it = addr.find(cp.get("node").s); if (it == addr.end()) continue;
      auto r = net::rpc(it->second.first, it->second.second, auth::lease_prefix() + "PUT " + shard + " " + std::to_string(newv), &img, 2000, 300000);
      if (!r.ok) throw std::runtime_error("PUT " + shard + " to " + cp.get("node").s + " failed: " + r.line + " (model left in maintenance mode)");
      ok++; copies++; bytes += img.size(); }
    if (!ok) throw std::runtime_error("shard " + shard + " has no live holder (model left in maintenance mode)");
    printf("  %-5s %9s -> %d node(s)\n", shard.c_str(), hs((double)img.size()).c_str(), ok); fflush(stdout);
  }
  Json r = Json::parse(auth::admin_call(http, "/admin/maintenance", "{\"on\":false}"));
  if (!r.get("ok").b) throw std::runtime_error("the leader refuses to resume serving: " + r.get("message").s + " (model left in maintenance mode)");
  printf("model restored: %d shard copies written (%s); %s\n", copies, hs((double)bytes).c_str(), r.get("message").s.c_str());
  if (c.h.corpus && !has_flag("--no-corpus")) {
    if (st.get("data").get("bytes").num() > 0) printf("the swarm already holds a corpus (%s): the backup's corpus was not restored (synczero data clear, then restore again, to replace it)\n", hs(st.get("data").get("bytes").num()).c_str());
    else { ChunkUploader up; up.http = http; size_t n = 0;
      for (auto& m : c.manifest) if (m.kind == "data") { std::string b; auto f = c.files.find("data/" + m.name); if (f == c.files.end() || !backup::read_file(f->second, b)) throw std::runtime_error("the backup has no chunk " + m.name); up.upload(b); n++; }
      up.commit(); printf("corpus restored: %zu chunks, %s (the leader copies every chunk to %d nodes)\n", n, hs((double)up.total).c_str(), (int)st.get("replication").num(2));
      for (auto& m : c.manifest) if (m.kind == "meta" && m.name == "sources.json") { std::string b; auto f = c.files.find("meta/sources.json"); if (f == c.files.end() || !backup::read_file(f->second, b)) continue;
        size_t k = 0; for (auto& x : Json::parse(b).a) { auth::admin_call(http, "/admin/data/source", x.dump()); k++; } printf("sources of the corpus restored: %zu (synczero data sources)\n", k); } }
  }
  printf("the swarm goes on from here: %s\n", st.get("life").get("train_intent").b ? "its own training resumes from the restored step by itself" : "synczero ctl train on makes it train by itself");
  return 0;
}

// Upload a (trained) local model into the running cluster: build each shard's file image from the local
// weights and write it to EVERY node holding a copy, as one new version, while the master keeps the
// model out of service so no request ever sees layers of two versions.
static int cmd_push(const std::string& local_dir, const std::string& master_http) {
  std::string perr; TrainPause tp; tp.http = master_http; if (!tp.pause(has_flag("--no-pause"), perr)) throw std::runtime_error(perr);   // (the swarm's own training goes on afterwards, from the model that was pushed)
  Cluster cl; cl.open(local_dir); Model m(cl.cfg, cl.resolver()); const Config& c = cl.cfg;
  Json st = Json::parse(http_call(master_http, "GET", "/status"));
  const Json& cj = st.get("config");
  if (cj.is_null()) throw std::runtime_error("master did not report a model config");
  if ((int)cj.get("vocab").num() != c.vocab || (int)cj.get("d").num() != c.d || (int)cj.get("layers").num() != c.layers || (int)cj.get("heads").num() != c.heads || (int)cj.get("ctx").num() != c.ctx || (int)cj.get("ff").num() != c.ff)
    throw std::runtime_error("model config mismatch: cluster " + cj.dump() + " vs local vocab=" + std::to_string(c.vocab) + " d=" + std::to_string(c.d) + " layers=" + std::to_string(c.layers) + " heads=" + std::to_string(c.heads) + " ctx=" + std::to_string(c.ctx) + " ff=" + ffs(c));
  { auto ltk = load_tokenizer(tokenizer_file(local_dir)); const Json& tj = st.get("master").get("tokenizer"); const std::string have = ltk ? ltk->hash() : "", want = tj.is_null() ? "" : tj.get("hash").s;   // a model and a swarm read the same tokens, or not at all
    if (have != want) throw std::runtime_error(want.empty() ? "this model has a tokenizer, the swarm's model is byte-level" : have.empty() ? "the swarm's model reads tokens (tokenizer " + want.substr(0, 16) + ") and " + local_dir + " has no tokenizer.bpe: it would not mean the same" : "this model's tokenizer (" + have.substr(0, 16) + ") is not the swarm's (" + want.substr(0, 16) + ")"); }
  std::map<std::string, std::pair<std::string, int>> addr;   // alive nodes
  for (auto& n : st.get("nodes").a) if (n.get("state").s == "alive") { std::string a = n.get("address").s; auto p = a.rfind(':'); addr[n.get("name").s] = {a.substr(0, p), atoi(a.c_str() + p + 1)}; }
  long newv = 0; for (auto& s : st.get("shards").a) newv = std::max<long>(newv, (long)s.get("version").num()); newv++;
  printf("pushing %s (%zu params) as version %ld to %zu alive nodes\n", local_dir.c_str(), count_params(c), newv, addr.size());
  auth::admin_call(master_http, "/admin/maintenance", "{\"on\":true}");
  size_t bytes = 0; int copies = 0;
  for (auto& s : st.get("shards").a) {
    std::string shard = s.get("name").s;
    std::string img = WeightStore::build(shard_specs(c, shard), [&](const std::string& t) -> const float* { return m.W(t); });
    int ok = 0;
    for (auto& cp : s.get("copies").a) {   // stale copies too; copies on dead nodes are refreshed by the master when those nodes return
      auto it = addr.find(cp.get("node").s); if (it == addr.end()) continue;
      auto r = net::rpc(it->second.first, it->second.second, auth::lease_prefix() + "PUT " + shard + " " + std::to_string(newv), &img, 2000, 120000);
      if (!r.ok) throw std::runtime_error("PUT " + shard + " to " + cp.get("node").s + " failed: " + r.line + " (model left in maintenance mode)");
      ok++; copies++; bytes += img.size();
    }
    if (!ok) throw std::runtime_error("shard " + shard + " has no live holder (model left in maintenance mode)");
    printf("  %-5s %9s -> %d node(s)\n", shard.c_str(), hs((double)img.size()).c_str(), ok); fflush(stdout);
  }
  Json r = Json::parse(auth::admin_call(master_http, "/admin/maintenance", "{\"on\":false}"));
  if (!r.get("ok").b) throw std::runtime_error("master refuses to resume serving: " + r.get("message").s + " (model left in maintenance mode)");
  printf("done: %d shard copies written (%s); %s; back in service\n", copies, hs((double)bytes).c_str(), r.get("message").s.c_str());
  return 0;
}

// ---- the corpus in the swarm: synczero data add PATH... [--chunk 4M] | list | clear  (docs/DESIGN.md, "The corpus lives in the swarm") ----------------------------------------------------
// `add` cuts the files into chunks and stores each on a node the leader names (the leader's repair then makes the other copies); the chunks are committed to the corpus in batches,
// in order, so an interrupted add leaves a corpus that ends cleanly at a chunk. The corpus is the files' bytes one after the other with a newline between files, exactly what
// `train --data DIRECTORY` reads, so `dtrain` on the swarm's corpus equals `train` on the same files.
static int cmd_data(const std::string& http) {
  const std::string what = A.size() > 1 ? A[1] : "list";
  if (what == "clear") { printf("%s\n", auth::admin_call(http, "/admin/data/clear", "{}").c_str()); return 0; }
  if (what == "cool") {   // synczero data cool [--k 10] [--m 4]: chunks that are only copied become erasure groups (K data + M parity blocks, each stored once, any K of them give the data back)
    const std::string body = "{\"k\":" + std::to_string((int)optd("--k", 10)) + ",\"m\":" + std::to_string((int)optd("--m", 4)) + "}"; Json j = Json::parse(auth::admin_call(http, "/admin/data/cool", body));
    printf("%s\n", j.get("message").s.c_str()); return j.get("ok").b ? 0 : 1; }
  if (what == "list") {
    Json st = Json::parse(http_call(http, "GET", "/status")); const Json& d = st.get("data");
    if (d.is_null() || d.get("shards").num() == 0) { printf("the swarm holds no corpus (synczero data add FILE)\n"); return 0; }
    printf("corpus in the swarm: %s in %ld chunks | at least %d copies of every chunk (replication %d) | being copied %ld, lost %ld, unlisted %ld\n", hs(d.get("bytes").num()).c_str(), (long)d.get("shards").num(), (int)d.get("copies_min").num(), (int)st.get("replication").num(2),
           (long)d.get("under_replicated").num(), (long)d.get("lost").num(), (long)d.get("orphans").num());
    if (d.get("shards").num() <= 40) {
      Json m = Json::parse(http_call(http, "GET", "/data/manifest")); Json req = Json::object(), names = Json::array(); for (auto& e : m.get("shards").a) names.push(e.a[0].s); req.set("names", names);
      Json h = Json::parse(http_call(http, "POST", "/data/holders", req.dump())); size_t off = 0;
      for (auto& e : m.get("shards").a) { printf("  %s  offset %10zu  %9s  %s  on %zu node(s)\n", e.a[0].s.c_str(), off, hs(e.a[1].num()).c_str(), e.a[2].s.substr(0, 12).c_str(), h.get(e.a[0].s).a.size()); off += (size_t)e.a[1].num(); }
    }
    return 0;
  }
  if (what == "cat") {   // the corpus, read back out of the swarm (every chunk is checked against its hash): to stdout, or to the file given
    Json m = Json::parse(http_call(http, "GET", "/data/manifest")); const auto& sh = m.get("shards").a; std::string path; for (size_t i = 2; i < A.size(); i++) if (A[i].rfind("--", 0) != 0) path = A[i];
    FILE* out = path.empty() ? stdout : fopen(path.c_str(), "wb"); if (!out) { fprintf(stderr, "cannot write %s\n", path.c_str()); return 1; }
    for (size_t i = 0; i < sh.size(); i += 64) {
      Json req = Json::object(), names = Json::array(); for (size_t j = i; j < std::min(sh.size(), i + 64); j++) names.push(sh[j].a[0].s); req.set("names", names);
      Json h = Json::parse(http_call(http, "POST", "/data/holders", req.dump()));
      for (size_t j = i; j < std::min(sh.size(), i + 64); j++) {
        data::Segment sg; sg.shard = sh[j].a[0].s; sg.off = 0; sg.len = (size_t)sh[j].a[1].num(); for (auto& x : h.get(sg.shard).a) sg.holders.push_back(x.s);
        std::string bytes, err; if (!data::fetch_segment(sg, nullptr, bytes, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
        if (data::content_hash(bytes) != sh[j].a[2].s) { fprintf(stderr, "chunk %s is damaged: its hash does not match the manifest\n", sg.shard.c_str()); return 1; }
        fwrite(bytes.data(), 1, bytes.size(), out);
      }
    }
    if (out != stdout) fclose(out); return 0;
  }
  if (what == "sources") {   // where the corpus came from: dataset, revision, license, which bytes of the corpus (recorded by `data add` from a directory's .source.json, see scripts/hf_fetch.py)
    Json st = Json::parse(http_call(http, "GET", "/status")); const Json& d = st.get("data"); const auto& src = d.get("sources").a;
    if (src.empty()) { printf("no source is recorded for the corpus (%s in the swarm). `synczero data add DIR` records the .source.json that scripts/hf_fetch.py writes; for your own text: --source-name NAME --source-license LICENSE [--source-url URL]\n", hs(d.get("bytes").num()).c_str()); return 0; }
    printf("the corpus (%s) comes from %zu source(s):\n", hs(d.get("bytes").num()).c_str(), src.size()); int i = 0;
    for (auto& s : src) {
      printf("  %d. %s%s  license %s  %s of text (corpus bytes %.0f .. %.0f)%s%s\n", ++i, s.get("dataset").s.c_str(), s.get("revision").s.empty() ? "" : ("  revision " + s.get("revision").s.substr(0, 10)).c_str(), s.get("license").s.empty() ? "UNKNOWN" : s.get("license").s.c_str(), hs(s.get("bytes").num()).c_str(), s.get("offset").num(), s.get("offset").num() + s.get("bytes").num(),
             s.get("partial").b ? "  (a part of the dataset)" : "", s.get("documents").num() > 0 ? ("  " + std::to_string((long)s.get("documents").num()) + " documents").c_str() : "");
      if (!s.get("url").s.empty()) printf("     %s\n", s.get("url").s.c_str());
    }
    return 0;
  }
  if (what != "add") { fprintf(stderr, "usage: synczero data add PATH... [--chunk 4M] [--source FILE | --source-name NAME --source-license LICENSE [--source-url URL]] | list | sources | cat [FILE] | clear\n"); return 2; }
  std::vector<std::string> paths; for (size_t i = 2; i < A.size(); i++) { if (A[i].rfind("--", 0) == 0) { i++; continue; } paths.push_back(A[i]); }
  if (paths.empty()) { fprintf(stderr, "usage: synczero data add PATH... [--chunk 4M]   (files, or directories of files)\n"); return 2; }
  const size_t chunk = parse_size(opt("--chunk", "4M")); if (chunk < 1024 || chunk > (32u << 20)) { fprintf(stderr, "--chunk must be between 1K and 32M\n"); return 2; }
  std::vector<std::string> files; std::vector<size_t> file_path; for (size_t pi = 0; pi < paths.size(); pi++) { auto v = corpus_files(paths[pi]); if (v.empty() || (v.size() == 1 && !std::filesystem::exists(v[0]))) { fprintf(stderr, "nothing to add at %s\n", paths[pi].c_str()); return 1; } for (auto& f : v) { files.push_back(f); file_path.push_back(pi); } }
  const double base_bytes = Json::parse(http_call(http, "GET", "/status")).get("data").get("bytes").num(); const bool had = base_bytes > 0;   // a corpus that already has data gets a newline before the next file, as `train --data DIRECTORY` puts one between files
  std::string buf; size_t total = 0, nchunks = 0; std::vector<Json> batch; std::string first, last;
  auto commit = [&]() { if (batch.empty()) return; Json arr = Json::array(); for (auto& e : batch) arr.push(e); Json b = Json::object(); b.set("shards", arr); batch.clear();
    Json r = Json::parse(auth::admin_call(http, "/admin/data/commit", b.dump())); if (!r.get("ok").b) throw std::runtime_error("the leader refused the chunks: " + r.get("message").s); };
  auto upload = [&](const std::string& part) {
    Json pl = Json::parse(auth::admin_call(http, "/admin/data/place", "{\"bytes\":" + std::to_string(part.size()) + "}")); if (!pl.get("ok").b) throw std::runtime_error(pl.get("message").s.empty() ? "no node to store the chunk" : pl.get("message").s);
    const std::string name = pl.get("name").s, hash = data::content_hash(part);
    auto r = net::rpc(pl.get("host").s, (int)pl.get("port").num(), auth::lease_prefix() + "TDPUT " + name + " " + hash, &part, 2000, 120000);
    if (!r.ok) throw std::runtime_error("storing " + name + " on node " + net::disp(pl.get("node").s) + " failed: " + r.line.substr(0, 100) + (r.line.find("forbidden") != std::string::npos ? " (the owner's key is needed)" : ""));
    batch.push_back(Json::object().set("name", name).set("size", part.size()).set("hash", hash)); if (first.empty()) first = name; last = name; total += part.size(); nchunks++;
    if (batch.size() >= 16) commit();
    if (nchunks % 25 == 0) { fprintf(stderr, "  %zu chunks, %s stored\n", nchunks, hs((double)total).c_str()); }
  };
  auto drain = [&](bool force) { while (buf.size() >= chunk || (force && !buf.empty())) { const std::string part = buf.substr(0, std::min(chunk, buf.size())); buf.erase(0, part.size()); upload(part); } };
  bool firstfile = true; std::vector<double> path_bytes(paths.size(), 0.0);   // how many bytes of the corpus each path became (a newline before every file but the very first)
  for (size_t fi = 0; fi < files.size(); fi++) {
    const std::string& f = files[fi];
    std::ifstream in(f, std::ios::binary); if (!in) { fprintf(stderr, "cannot read %s\n", f.c_str()); return 1; }
    if (!firstfile || had) { buf += '\n'; path_bytes[file_path[fi]] += 1; } firstfile = false;
    std::string blk(chunk, '\0'); while (in) { in.read(&blk[0], (std::streamsize)chunk); const size_t n = (size_t)in.gcount(); if (!n) break; buf.append(blk, 0, n); path_bytes[file_path[fi]] += (double)n; drain(false); }
  }
  drain(true); commit();
  // provenance: where these bytes came from. A directory's .source.json (made by scripts/hf_fetch.py), or --source FILE, or --source-name/--source-license for text of your own.
  { double off = base_bytes; int recorded = 0; std::string given = opt("--source", "");
    for (size_t pi = 0; pi < paths.size(); pi++) {
      Json rec; bool have = false; std::string sf = given.empty() ? (std::filesystem::is_directory(paths[pi]) ? paths[pi] + "/.source.json" : "") : given;
      if (!sf.empty() && std::filesystem::exists(sf)) { std::ifstream sfin(sf); std::string txt((std::istreambuf_iterator<char>(sfin)), {}); try { rec = Json::parse(txt); have = rec.t == Json::Obj; } catch (std::exception&) { fprintf(stderr, "(%s is not valid JSON: no source recorded for %s)\n", sf.c_str(), paths[pi].c_str()); } }
      if (!have && !opt("--source-name", "").empty()) { rec = Json::object().set("kind", "local").set("dataset", opt("--source-name", "")).set("license", opt("--source-license", "")).set("url", opt("--source-url", "")); have = true; }
      if (have) { Json out = Json::object(); for (auto& kv : rec.o) if (kv.first != "offset" && kv.first != "bytes") out.set(kv.first, kv.second); out.set("offset", off).set("bytes", path_bytes[pi]); rec = out;   // (these two are the corpus' own bookkeeping: whatever a file says about them is dropped)
        try { Json r = Json::parse(auth::admin_call(http, "/admin/data/source", rec.dump())); if (r.get("ok").b) recorded++; else fprintf(stderr, "(the leader did not record the source of %s: %s)\n", paths[pi].c_str(), r.get("message").s.c_str()); } catch (std::exception& e) { fprintf(stderr, "(the source of %s was not recorded: %s)\n", paths[pi].c_str(), e.what()); } }
      off += path_bytes[pi]; }
    if (recorded) printf("recorded %d source(s) of the text (synczero data sources)\n", recorded); else printf("note: no source recorded for this text (a .source.json in the directory, or --source-name NAME --source-license LICENSE): synczero data sources shows where a corpus came from\n"); }
  Json st = Json::parse(http_call(http, "GET", "/status")); const Json& d = st.get("data");
  printf("added %s in %zu chunks (%s .. %s) from %zu file(s); the swarm's corpus is now %s in %ld chunks; the leader copies every chunk to %d nodes (synczero ctl status shows the DATA line)\n", hs((double)total).c_str(), nchunks, first.c_str(), last.c_str(), files.size(),
         hs(d.get("bytes").num()).c_str(), (long)d.get("shards").num(), (int)st.get("replication").num(2));
  return 0;
}

// ---- the tokenizer: synczero tokenizer train PATH... --vocab 8192 --out tokenizer.bpe [--max-bytes 200M] | stats TOKENIZER PATH... | encode TOKENIZER TEXT | decode TOKENIZER ID... (src/bpe.hpp) ----
static int cmd_tokenizer() {
  const std::string what = A.size() > 1 ? A[1] : "";
  auto positional = [&](size_t from) { std::vector<std::string> v; for (size_t i = from; i < A.size(); i++) { if (A[i].rfind("--", 0) == 0) { i++; continue; } v.push_back(A[i]); } return v; };
  auto load = [&](const std::string& f, bpe::Tokenizer& t) { std::ifstream in(f, std::ios::binary); std::string txt((std::istreambuf_iterator<char>(in)), {}); if (!in || !bpe::Tokenizer::parse(txt, t)) { fprintf(stderr, "%s is not a tokenizer file (synczero tokenizer train ... makes one)\n", f.c_str()); return false; } return true; };
  auto corpus = [&](const std::vector<std::string>& paths, size_t max_bytes) { std::string text; for (auto& p : paths) { std::string t = load_corpus(p); if (!text.empty()) text += '\n'; text += t; if (max_bytes && text.size() >= max_bytes) break; }
    if (max_bytes && text.size() > max_bytes) { text.resize(max_bytes); const size_t nl = text.rfind('\n'); if (nl != std::string::npos && nl > max_bytes / 2) text.resize(nl + 1); } return text; };
  if (what == "train") {
    const auto paths = positional(2); if (paths.empty()) { fprintf(stderr, "usage: synczero tokenizer train PATH... [--vocab 8192] [--out tokenizer.bpe] [--max-bytes 200M]   (files or directories of text; documents separated by a line <|endoftext|>)\n"); return 2; }
    const int vocab = (int)optd("--vocab", 8192); if (vocab < 257 || vocab > 262144) { fprintf(stderr, "--vocab must be between 257 and 262144\n"); return 2; }
    const std::string text = corpus(paths, parse_size(opt("--max-bytes", "0"))); if (text.empty()) { fprintf(stderr, "no text at %s\n", paths[0].c_str()); return 1; }
    const auto t0 = std::chrono::steady_clock::now(); bpe::Tokenizer tk = bpe::train(text, vocab, 2, [&](int done, int want) { fprintf(stderr, "  %d of %d merges\n", done, want); });
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); const std::string out = opt("--out", "tokenizer.bpe");
    { std::ofstream f(out, std::ios::binary); f << tk.serialize(); if (!f) { fprintf(stderr, "cannot write %s\n", out.c_str()); return 1; } }
    const auto ids = tk.encode(text);
    printf("tokenizer %s: %d symbols (256 bytes + %zu merges + end-of-text) learned from %s in %.1f s; on that text %.2f bytes per token (%zu tokens); hash %.16s\n", out.c_str(), tk.vocab(), tk.merges.size(), hs((double)text.size()).c_str(), secs, (double)text.size() / std::max<size_t>(1, ids.size()), ids.size(), tk.hash().c_str());
    return 0;
  }
  if (what == "stats") {
    const auto args = positional(2); if (args.size() < 2) { fprintf(stderr, "usage: synczero tokenizer stats TOKENIZER PATH...\n"); return 2; }
    bpe::Tokenizer tk; if (!load(args[0], tk)) return 1; const std::string text = corpus({args.begin() + 1, args.end()}, parse_size(opt("--max-bytes", "0")));
    const auto ids = tk.encode(text); std::vector<size_t> use(tk.vocab(), 0); for (int id : ids) use[id]++; size_t used = 0; for (auto u : use) used += u > 0;
    printf("%s of text -> %zu tokens: %.2f bytes per token; %zu of %d symbols occur; hash %.16s\n", hs((double)text.size()).c_str(), ids.size(), (double)text.size() / std::max<size_t>(1, ids.size()), used, tk.vocab(), tk.hash().c_str());
    std::vector<int> order(tk.vocab()); for (int i = 0; i < tk.vocab(); i++) order[i] = i; std::sort(order.begin(), order.end(), [&](int a, int b) { return use[a] != use[b] ? use[a] > use[b] : a < b; });
    printf("most frequent:"); for (int i = 0; i < 12 && use[order[i]] > 0; i++) { std::string b = tk.token_bytes(order[i]); for (auto& c : b) if (c == '\n') c = '~'; printf(" [%s]x%zu", b.c_str(), use[order[i]]); } puts("");
    return 0;
  }
  if (what == "encode" || what == "decode") {
    const auto args = positional(2); if (args.empty()) { fprintf(stderr, "usage: synczero tokenizer %s TOKENIZER %s\n", what.c_str(), what == "encode" ? "TEXT   (or: --file PATH)" : "ID..."); return 2; }
    bpe::Tokenizer tk; if (!load(args[0], tk)) return 1;
    if (what == "encode") { std::string text; const std::string f = opt("--file", ""); if (!f.empty()) { std::ifstream in(f, std::ios::binary); text.assign((std::istreambuf_iterator<char>(in)), {}); } else if (args.size() > 1) text = args[1]; else text.assign((std::istreambuf_iterator<char>(std::cin)), {});
      const auto ids = tk.encode(text); for (size_t i = 0; i < ids.size(); i++) printf("%s%d", i ? " " : "", ids[i]); puts(""); return 0; }
    std::vector<int> ids; for (size_t i = 1; i < args.size(); i++) ids.push_back(atoi(args[i].c_str())); { const std::string out = tk.decode(ids); fwrite(out.data(), 1, out.size(), stdout); } puts(""); return 0;   // (binary-safe: a token may be a NUL byte)
  }
  fprintf(stderr, "usage: synczero tokenizer train PATH... [--vocab 8192] [--out tokenizer.bpe] [--max-bytes 200M] | stats TOKENIZER PATH... | encode TOKENIZER TEXT | decode TOKENIZER ID...\n"); return 2;
}

static std::string dur(double s) { char b[32]; if (s < 90) snprintf(b, 32, "%.0fs", s); else if (s < 5400) snprintf(b, 32, "%.0fm%02.0fs", s / 60, std::fmod(s, 60)); else snprintf(b, 32, "%.1fh", s / 3600); return b; }


// Export the cluster's current weights into a local model directory (the inverse of push). Refuses if the shards are not all at one version.
static long g_pulled_version = -1;   // (the version the last cmd_pull read)
static int cmd_pull(const std::string& local_dir, const std::string& master_http) {
  Json st = Json::parse(http_call(master_http, "GET", "/status")); const Json& cj = st.get("config");
  if (cj.is_null()) throw std::runtime_error("master did not report a model config");
  Config c; c.vocab = (int)cj.get("vocab").num(); c.d = (int)cj.get("d").num(); c.layers = (int)cj.get("layers").num(); c.heads = (int)cj.get("heads").num(); c.ctx = (int)cj.get("ctx").num(); c.ff = (int)cj.get("ff").num(); c.arch = (int)cj.get("arch").num(0); c.kvh = (int)cj.get("kv_heads").num(0); c.experts = (int)cj.get("experts").num(0); c.topk = (int)cj.get("topk").num(0); c.egroup = (int)cj.get("egroup").num(0); if (c.kvh == c.heads) c.kvh = 0;
  if (!std::filesystem::exists(local_dir + "/cluster.txt")) Cluster::create(local_dir, c, 1);
  if (!st.get("master").get("tokenizer").is_null()) { const std::string txt = http_call(master_http, "GET", "/tokenizer"); std::ofstream(tokenizer_file(local_dir), std::ios::binary) << txt; }   // a model that reads tokens comes with its tokenizer
  Cluster cl; cl.open(local_dir); Model m(cl.cfg, cl.resolver());
  if (cl.cfg.d != c.d || cl.cfg.layers != c.layers || cl.cfg.heads != c.heads || cl.cfg.ctx != c.ctx || cl.cfg.ff != c.ff) throw std::runtime_error("local model dimensions differ from the cluster's");
  std::map<std::string, std::pair<std::string, int>> addr;
  for (auto& n : st.get("nodes").a) if (n.get("state").s == "alive") { std::string a = n.get("address").s; auto p = a.rfind(':'); addr[n.get("name").s] = {a.substr(0, p), atoi(a.c_str() + p + 1)}; }
  long v0 = -1;
  for (auto& s : st.get("shards").a) { long v = (long)s.get("version").num(); if (v0 < 0) v0 = v; else if (v != v0) throw std::runtime_error("shards are at different versions (" + s.get("name").s + " is at " + std::to_string(v) + ", others at " + std::to_string(v0) + "): a push or training run is not finished"); }
  for (auto& s : st.get("shards").a) {
    std::string shard = s.get("name").s, w, o; bool got = false;
    for (auto& cp : s.get("copies").a) {
      auto it = addr.find(cp.get("node").s); if (it == addr.end() || !cp.get("fresh").b) continue;
      auto r = net::rpc(it->second.first, it->second.second, "GET " + shard, nullptr, 2000, 120000); if (!r.ok) continue;
      split_bundle(r.payload, w, o); got = true; break;
    }
    if (!got) throw std::runtime_error("no live fresh copy of shard " + shard);
    WeightStore ws; ws.adopt(w);
    for (auto& sp : shard_specs(c, shard)) memcpy(m.W(sp.name), ws.data(sp.name), spec_numel(sp) * sizeof(float));
  }
  for (auto& n : cl.nodes) n->ws.flush();
  g_pulled_version = v0; printf("pulled version %ld (%zu parameters) into %s\n", v0, count_params(c), local_dir.c_str()); return 0;
}

// The model while no node runs: "hibernating" (docs/DESIGN.md, "A living model that hibernates"). Everything a node stores stays on its disk - the shards, the optimizer state, the swarm's own state - so
// the model is exactly where it was, ready; this says so from a node's data directory, with nothing awake (`synczero ctl status` when no swarm answers).
static bool print_hibernation(const std::string& dir) {
  std::ifstream f(dir + "/master-state/master.txt"); if (!f) return false;
  std::string k, swarm_id, args; bool intent = false; long version = -1; int shards = 0, R = 0; Config c;
  { std::ifstream g(dir + "/swarm.id"); g >> swarm_id; }
  while (f >> k) {
    if (k == "config") f >> c.vocab >> c.d >> c.layers >> c.heads >> c.ctx >> FfTok{c}; else if (k == "replication") f >> R;
    else if (k == "swarm_id") { std::string s; f >> s; if (swarm_id.empty()) swarm_id = s; }
    else if (k == "train_intent") { std::string r; std::getline(f, r); args = intent::normalize(r); intent = true; }
    else if (k == "shard") { std::string n; int created = 0; long v = 0; f >> n >> created >> v; shards++; version = std::max(version, v); }
    else { std::string skip; std::getline(f, skip); }
  }
  std::vector<std::string> mine; long step = -1; size_t bytes = 0;
  std::error_code ec; for (auto& e : std::filesystem::directory_iterator(dir + "/shards", ec)) {
    if (e.path().stem().string().find('.') != std::string::npos) continue;   // a snapshot set (l0.s100.bin) is not a shard copy
    if (e.path().extension() == ".bin") { mine.push_back(e.path().stem().string()); bytes += (size_t)e.file_size(); }
    if (e.path().extension() == ".opt") { std::ifstream o(e.path(), std::ios::binary); char h[16]; if (o.read(h, 16) && memcmp(h, "SWOPT001", 8) == 0) { uint64_t s = 0; memcpy(&s, h + 8, 8); step = std::max<long>(step, (long)s); } }
  }
  std::sort(mine.begin(), mine.end());
  std::string held; for (auto& s : mine) held += (held.empty() ? "" : " ") + s;
  printf("HIBERNATING  no swarm is awake on this network. The model is stored in this machine's directory %s and ready: start a node and it wakes.\n", dir.c_str());
  printf("  swarm %.8s | model d=%d, %d layers, %d heads, context %d (%zu parameters in %d shards) at version %ld%s | replication %d\n", swarm_id.c_str(), c.d, c.layers, c.heads, c.ctx, count_params(c), shards, version, step >= 0 ? (", optimizer step " + std::to_string(step)).c_str() : "", R);
  printf("  this node keeps %zu of the %d shards (%s: %s)%s\n", mine.size(), shards, hs((double)bytes).c_str(), held.c_str(), (int)mine.size() < shards ? " - the others are on other nodes; the swarm is awake once every shard has a node" : " - the whole model: this node alone can wake the swarm");
  printf("  %s\n", intent ? ("the swarm trains by itself (" + (args.empty() ? std::string("default options") : args) + "): as soon as the model is whole again and a node that holds the owner's key is up, training goes on from the last snapshot").c_str() : "training: off (synczero ctl train on makes the swarm train by itself)");
  return true;
}
static std::string node_dir_for_status() { const std::string home_s = os::home_dir(); const char* home = home_s.c_str(); return opt("--dir", std::string(home && *home ? home : ".") + "/.synczero/worker"); }

// What to show for a node/route/copy entry: its short label (random worker IDs are long), else the name.
static std::string lab(const Json& j, const char* base) { std::string l = j.get("label").s; return l.empty() ? j.get(base).s : l; }
static void print_cluster(const Json& s) {
  std::string h = s.get("health").s; for (auto& ch : h) ch = toupper(ch);
  auto& m = s.get("model"); auto& cp = s.get("capacity");
  printf("cluster %s | replication R=%d | nodes %d/%d alive | model %s (x%d = %s stored) | usable capacity %s%s\n", h.c_str(), (int)s.get("replication").num(),
         (int)s.get("nodes_alive").num(), (int)s.get("nodes_total").num(), hs(m.get("bytes").num()).c_str(), (int)s.get("replication").num(), hs(cp.get("bytes_stored_at_full_replication").num()).c_str(),
         hs(cp.get("usable_model_bytes").num()).c_str(), cp.get("has_unlimited_nodes").b ? " (+unlimited nodes)" : "");
  auto& pl = s.get("pipeline");
  if (!pl.is_null()) {
    if (pl.get("available").b) { std::string r; for (auto& h : pl.get("route").a) { std::string ss; for (auto& x : h.get("shards").a) ss += (ss.empty() ? "" : ",") + x.s; r += (r.empty() ? "" : " -> ") + lab(h, "node") + "[" + ss + "]"; }
      printf("pipeline: %d hops: %s\n", (int)pl.get("hops").num(), r.c_str()); }
    else printf("pipeline: UNAVAILABLE (%s)\n", pl.get("error").s.c_str());
  }
  { auto& sv = s.get("serving"); if (!sv.is_null() && sv.get("precision").s == "int8") printf("serving: int8 weights of version %ld (a quarter of the bytes: faster answers; training and audits stay float32)%s\n", (long)sv.get("version").num(), sv.get("mode").s == "training" ? ", published snapshots while it trains" : ""); }
  { auto& sv = s.get("serving"); if (!sv.is_null() && sv.get("mode").s != "live")   // live is the normal case; say it when the model is being served from a snapshot or is out of service
      printf("serving: %s%s\n", sv.get("mode").s == "training" ? "the model keeps answering while it trains - requests get version " : "out of service (a weight update is running)", sv.get("mode").s == "training" ? std::to_string((long)sv.get("version").num()).c_str() : ""); }
  { auto& pf = s.get("perf"); if (!pf.is_null() && pf.get("hops_done").num() > 0)
      printf("latency: %.0f hops, avg %.2f ms per hop (worker compute %.2f ms) | steps: %.0f prefill, %.0f cached decode, %.0f recoveries | batching %s%s: %.0f batches, avg %.1f sessions each\n", pf.get("hops_done").num(), pf.get("avg_hop_ms").num(), pf.get("avg_worker_compute_ms").num(),
             pf.get("prefill_steps").num(), pf.get("decode_steps").num(), pf.get("recoveries").num(), pf.get("batching").b ? "on" : "off", pf.get("batching").b ? (pf.get("batching_engaged").b ? " (engaged)" : " (idle: hops cost only < 0.6 ms)") : "", pf.get("batches").num(), pf.get("avg_batch").num()); }
  { auto& ms = s.get("master"); auto& nt = s.get("network");
    if (!ms.is_null() && !nt.is_null()) {
      printf("MASTER  term %d  api %s  control :%d | up %s | rss %s | load %.1f on %d hw threads | state dir free %s\n", (int)ms.get("term").num(), ms.get("address").s.c_str(), (int)ms.get("control_port").num(), dur(ms.get("uptime_s").num()).c_str(),
             hs(ms.get("rss_bytes").num()).c_str(), ms.get("load1").num(), (int)ms.get("hw_threads").num(), hs(ms.get("state_dir_fs_free_bytes").num()).c_str());
      printf("OWNER   %s\n", ms.get("owner").s.empty() ? "none: an OPEN swarm - anyone who can reach it may train, push to and administer it" : ("key " + ms.get("owner").s + "...: only the owner's signature may train, push, grow or change replication; the model is used by running a node").c_str());
      { auto& sd = s.get("life").get("always_on"); if (!sd.is_null()) for (auto& e : sd.a) printf("ALWAYS-ON %s is %s and holds %ld of %ld shards%s\n", e.get("label").s.c_str(), e.get("alive").b ? "up" : "down", (long)e.get("shards").num(), (long)e.get("of").num(), e.get("shards").num() >= e.get("of").num() && e.get("of").num() > 0 ? ": the whole model - this node alone can wake the swarm" : ""); }
      { auto& tl = ms.get("trainers"); if (!tl.is_null() && !tl.a.empty()) { std::string l; for (auto& e : tl.a) l += (l.empty() ? "" : ", ") + e.get("label").s; printf("TRAINERS nodes the owner allowed to train: %s (they sign a training run with their own key and nothing else)\n", l.c_str()); } }
      { auto& lf = s.get("life"); if (!lf.is_null()) {
          const std::string ts = lf.get("training").s, note = lf.get("note").s; const auto& trn = s.get("training");
          printf("LIFE    %s | %s%s%s\n", lf.get("state").s == "awake" ? "awake" : "waking (the model is not complete yet)",
                 lf.get("train_intent").b ? "the swarm trains by itself" : "the swarm does not train by itself (ctl train on)",
                 ts == "auto" ? (": running at step " + std::to_string((long)trn.get("step").num()) + ", loss " + std::to_string(trn.get("loss").num()).substr(0, 5)).c_str() : ts == "waiting" ? ": waiting" : ts == "manual" ? "; a trainer was started by hand" : "",
                 note.empty() ? "" : (" - " + note).c_str()); } }
      printf("NETWORK %d/%d nodes alive on %d machine(s) | %d compute threads in use of %d hw threads | disk quota %s (used %s) | RAM quota %s (in use %s) | machine disks: %s free of %s\n",
             (int)nt.get("nodes_alive").num(), (int)nt.get("nodes_total").num(), (int)nt.get("machines").num(), (int)nt.get("threads_configured").num(), (int)nt.get("hw_threads_total").num(),
             nt.get("disk_quota_unlimited_nodes").b ? "unlimited+" : hs(nt.get("disk_quota_bytes").num()).c_str(), hs(nt.get("disk_used_bytes").num()).c_str(), hs(nt.get("ram_quota_bytes").num()).c_str(), hs(nt.get("ram_in_use_bytes").num()).c_str(),
             hs(nt.get("machine_fs_free_bytes").num()).c_str(), hs(nt.get("machine_fs_total_bytes").num()).c_str());
      { const Json& up = ms.get("update"); if (!up.is_null() && !up.get("version").s.empty()) { std::string bh; for (auto& e : up.get("behind").a) bh += (bh.empty() ? "" : ", ") + e.s;
          printf("UPDATE  release %s (%s, arithmetic %s) is in the swarm: %d of %d nodes run it%s%s\n", up.get("version").s.c_str(), up.get("platform").s.c_str(), up.get("numerics").s.c_str(), (int)up.get("nodes_current").num(), (int)up.get("nodes_total").num(),
                 up.get("held_back").b ? " - NOT installed by itself: its arithmetic is not the swarm's, the owner decides" : (up.get("paused_by").a.empty() ? "" : (" - PAUSED: the new program did not work on " + up.get("paused_by").a[0].s + " and was rolled back there; nobody else installs it").c_str()), bh.empty() ? "" : (" | still on an older one: " + bh).c_str()); } }
      { std::vector<double> rv; double smax = 0; std::string slow; for (auto& x : s.get("nodes").a) for (auto& kv : x.get("rtt_ms").o) { const double ms = kv.second.num(); rv.push_back(ms); if (ms > smax) { smax = ms; slow = x.get("label").s + " -> " + kv.first; } }
        if (!rv.empty()) { std::sort(rv.begin(), rv.end()); printf("LATENCY round trip between nodes, %zu pairs measured: median %.2f ms, slowest %.2f ms (%s); a route prefers the nearer node\n", rv.size(), rv[rv.size() / 2], smax, slow.c_str()); } }
      { std::map<std::string, int> where; int located = 0, all = 0; for (auto& x : s.get("nodes").a) { if (x.get("state").s != "alive") continue; all++; if (!x.get("located").b) continue; located++; std::string pl = x.get("place").s; for (auto& ch : pl) if (ch == '_') ch = ' ';
          if (pl.empty()) { char b[48]; snprintf(b, sizeof b, "%.1f,%.1f", x.get("lat").num(), x.get("lon").num()); pl = b; } where[pl]++; }
        if (located) { std::string l; for (auto& [k, v] : where) l += (l.empty() ? "" : ", ") + k + (v > 1 ? " x" + std::to_string(v) : std::string()); printf("PLACES  %d of %d nodes say where they are: %s\n", located, all, l.c_str()); } }
      printf("        model %s x%d replicas = %s stored = %.2f%% of the disk quota; usable model capacity %s\n", hs(nt.get("model_bytes").num()).c_str(), (int)s.get("replication").num(), hs(nt.get("model_stored_bytes").num()).c_str(),
             100 * nt.get("model_fill").num(), hs(nt.get("usable_model_bytes").num()).c_str());
    } }
  printf("%-8s %-5s %-15s %-17s %-8s %-18s %-17s %6s %4s %-11s %s\n", "NODE", "STATE", "ADDRESS", "DISK used/quota", "FS free", "WRITES 24h/budget", "RAM used/quota", "RAMhit", "SESS", "THR load/hw", "SHARDS");
  for (auto& n : s.get("nodes").a) {
    std::string sh; for (auto& x : n.get("shards").a) sh += (sh.empty() ? "" : ",") + x.s;
    auto pair = [](double used, double quota) { return hs(used) + "/" + (quota ? hs(quota) : std::string("inf")); };
    double hits = n.get("cache_hits").num(), miss = n.get("cache_misses").num(); char hr[16]; if (hits + miss > 0) snprintf(hr, 16, "%.0f%%", 100 * hits / (hits + miss)); else snprintf(hr, 16, "-");
    char cpu[32]; snprintf(cpu, 32, "%d %.1f/%d", (int)n.get("threads").num(), n.get("load1").num(), (int)n.get("hw_threads").num());
    const std::string wrp = pair(n.get("writes_24h_bytes").num(), n.get("write_budget_bytes").num());
    printf("%-8s %-5s %-15s %-17s %-8s %-18s %-17s %6s %4d %-11s %s\n", lab(n, "name").c_str(), n.get("state").s.substr(0, 5).c_str(), n.get("address").s.c_str(), pair(n.get("used_bytes").num(), n.get("quota_bytes").num()).c_str(),
           hs(n.get("fs_free_bytes").num()).c_str(), wrp.c_str(), pair(n.get("ram_weights_bytes").num() + n.get("ram_kv_bytes").num(), n.get("ram_quota_bytes").num()).c_str(), hr, (int)n.get("sessions").num(), cpu, sh.c_str());
  }
  { auto& tr = s.get("training"); if (!tr.is_null() && tr.get("step").num() > 0)
      { const int ts = (int)tr.get("steps").num(); printf("TRAINING %s: step %d%s | loss %.3f | gnorm %.2f | lr %.5f | %.0f tok/s\n", tr.get("active").b ? "running" : "last run", (int)tr.get("step").num(), ts > 0 ? ("/" + std::to_string(ts)).c_str() : " (no end)", tr.get("loss").num(), tr.get("gnorm").num(), tr.get("lr").num(), tr.get("tok_s").num()); } }
  { auto& d = s.get("data"); if (!d.is_null() && d.get("shards").num() > 0) {   // the corpus that lives in the swarm
      const int rep = (int)s.get("replication").num(2), mn = (int)d.get("copies_min").num(); const long under = (long)d.get("under_replicated").num(), lost = (long)d.get("lost").num(), orph = (long)d.get("orphans").num();
      printf("DATA    corpus in the swarm: %s in %ld chunks | every chunk on at least %d node(s) (replication %d)%s%s%s\n", hs(d.get("bytes").num()).c_str(), (long)d.get("shards").num(), mn, rep,
             under ? (" | " + std::to_string(under) + " being copied").c_str() : "", lost ? (" | " + std::to_string(lost) + " LOST (no live copy)").c_str() : "", orph ? (" | " + std::to_string(orph) + " unlisted chunks, to be dropped").c_str() : ""); } }
  { auto& d = s.get("data"); if (!d.is_null() && d.get("erasure_groups").num() > 0) {   // chunks stored as erasure groups
      const double corpus = std::max(1.0, d.get("bytes").num()), stored = d.get("stored_bytes").num(); const int k = (int)d.get("erasure_k").num(), m = (int)d.get("erasure_m").num(), rep = (int)s.get("replication").num(2); const long rb = (long)d.get("rebuilding").num();
      printf("ERASURE %ld groups of %d data + %d parity blocks, each block stored once: any %d of the %d give the data back, %d nodes may be lost | the corpus takes %s on the disks = %.2fx its size (plain copies at replication %d: %dx)%s\n", (long)d.get("erasure_groups").num(), k, m, k, k + m, m, hs(stored).c_str(), stored / corpus, rep, rep, rb ? (" | " + std::to_string(rb) + " blocks being rebuilt").c_str() : ""); } }
  { const auto& au = s.get("audit"); if (!au.is_null() && (au.get("runs").num() > 0 || !au.get("distrusted").a.empty())) {   // do the nodes compute what the swarm computes?
      std::string dl; for (auto& x : au.get("distrusted").a) dl += (dl.empty() ? "" : ", ") + x.s;
      printf("AUDIT   %ld audits (one every %.0f s: all holders of a shard compute the same input, the answers are compared), %ld wrong answers, %ld disputes%s%s\n", (long)au.get("runs").num(), au.get("interval_s").num(), (long)au.get("mismatches").num(), (long)au.get("disputes").num(), dl.empty() ? "" : (" | DISTRUSTED (the owner may forgive: ctl forgive NODE): " + dl).c_str(), au.get("last").s.empty() ? "" : (" | last: " + au.get("last").s).c_str()); } }
  { const auto& md = s.get("model"); const auto& cf = s.get("config"); const auto& tt = s.get("totals"); const auto& tr = s.get("training"); const auto& nt = s.get("network");   // how big the network is, what it has done in total, how fast it works now
    auto big = [](double v) { char b[32]; if (v >= 1e9) snprintf(b, sizeof b, "%.2f B", v / 1e9); else if (v >= 1e6) snprintf(b, sizeof b, "%.2f M", v / 1e6); else if (v >= 1e3) snprintf(b, sizeof b, "%.1f K", v / 1e3); else snprintf(b, sizeof b, "%.0f", v); return std::string(b); };
    if (!md.is_null() && md.get("params").num() > 0) printf("MODEL   %s parameters (%d layers, d %d, ctx %d, vocab %d%s), %s per copy | %d of %d nodes alive, %d threads, disk quota %s\n", big(md.get("params").num()).c_str(), (int)md.get("layers").num(), (int)md.get("d_model").num(), (int)cf.get("ctx").num(), (int)cf.get("vocab").num(), ((md.get("arch").s == "llama" ? std::string(", llama blocks") : std::string()) + (md.get("experts").num() > 1 ? ", " + std::to_string((int)md.get("experts").num()) + " experts, top-" + std::to_string((int)md.get("topk").num()) : std::string())).c_str(),
        hs(md.get("bytes").num()).c_str(), (int)nt.get("nodes_alive").num(), (int)nt.get("nodes_total").num(), (int)nt.get("threads_configured").num(), nt.get("disk_quota_unlimited_nodes").b ? "unlimited+" : hs(nt.get("disk_quota_bytes").num()).c_str());
    if (!tt.is_null()) {
      printf("TOTALS  trained on %s tokens in all (%s steps in the last run) | served %ld requests: %s prompt + %s generated tokens\n", big(tt.get("trained_tokens").num()).c_str(), big(tr.get("step").num()).c_str(), (long)tt.get("requests").num(), big(tt.get("served_prompt_tokens").num()).c_str(), big(tt.get("served_new_tokens").num()).c_str());
      double last = 0; { const auto& rc = s.get("requests").get("recent"); if (!rc.is_null() && !rc.a.empty()) last = rc.a.back().get("tok_per_s").num(); }
      printf("RATES   training %.0f tok/s%s | inference %.1f tok/s generated over the last minute (%ld requests)%s\n", tr.get("tok_s").num(), tr.get("active").b ? "" : " (not running)", tt.get("serve_tok_s_60s").num(), (long)tt.get("requests_60s").num(), last > 0 ? (", the last answer " + std::to_string((int)(last + 0.5)) + " tok/s").c_str() : ""); } }
  { auto& t = s.get("master").get("tokenizer"); if (!t.is_null()) printf("TOKENS  the model reads and writes tokens: %d symbols (tokenizer %.16s)\n", (int)t.get("vocab").num(), t.get("hash").s.c_str()); }
  { auto& d = s.get("data"); if (!d.is_null() && !d.get("sources").a.empty()) { std::string l; for (auto& x : d.get("sources").a) { if (!l.empty()) l += ", "; l += x.get("dataset").s + " (" + (x.get("license").s.empty() ? "license unknown" : x.get("license").s) + ", " + hs(x.get("bytes").num()) + ")"; }
      printf("SOURCES %s   (synczero data sources)\n", l.substr(0, 400).c_str()); } }
  { const double ag = s.get("int8_snapshot_age_s").num(); if (!s.get("int8_every_h").is_null()) { if (ag >= 0) printf("INT8    inference runs on an int8 snapshot of the float32 model, %.1f h old (a new one every %.1f h; synczero ctl serve int8-every HOURS)\n", ag / 3600.0, s.get("int8_every_h").num()); else printf("INT8    no int8 snapshot yet (one every %.1f h)\n", s.get("int8_every_h").num()); } }
  { auto& b = s.get("budget"); if (!b.is_null() && b.get("mode").s == "accounts") {
      printf("TOKENS  accounts: %ld (%ld browsers) | earned %.0f, spent %.0f | earn rate %.2f per training token, prompt cost %.2f (synczero ctl accounts)\n", (long)b.get("accounts").num(), (long)b.get("web_accounts").num(), b.get("earned_total").num(), b.get("spent_total").num(), b.get("earn_rate").num(), b.get("prompt_cost").num());
  } }
  { auto& rq = s.get("requests"); if (!rq.is_null()) {
      size_t na = rq.get("active").a.size(); printf("REQUESTS %zu running", na);
      for (auto& x : rq.get("active").a) printf(" | %s: %d tok in %.1fs", x.get("id").s.c_str(), (int)x.get("new_tokens").num(), x.get("seconds").num());
      auto& rc = rq.get("recent").a; if (!rc.empty()) { printf("\n  recent:"); for (size_t i = rc.size() > 4 ? rc.size() - 4 : 0; i < rc.size(); i++) printf(" [%s %d+%d tok %.1f tok/s%s]", rc[i].get("id").s.c_str(), (int)rc[i].get("prompt_tokens").num(), (int)rc[i].get("new_tokens").num(), rc[i].get("tok_per_s").num(), rc[i].get("error").s.empty() ? "" : " FAILED"); }
      printf("\n"); } }
  printf("%-6s %4s  %-6s %s\n", "SHARD", "VER", "HEALTH", "COPIES (* = fresh, alive)");
  for (auto& x : s.get("shards").a) {
    std::string cs; for (auto& c : x.get("copies").a) cs += (cs.empty() ? "" : " ") + lab(c, "node") + (c.get("fresh").b ? "*" : c.get("alive").b ? "(stale)" : "(dead)");
    printf("%-6s %4d  %-6s %s\n", x.get("name").s.c_str(), (int)x.get("version").num(), x.get("health").s.c_str(), cs.c_str());
  }
}

// Bytes this process has caused to be written to storage (Linux /proc/self/io), so the wear a run causes is visible.
static double disk_written_gb() { std::ifstream f("/proc/self/io"); std::string k; double v; while (f >> k >> v) if (k == "write_bytes:") return v / 1e9; return -1; }
static void print_status(Cluster& cl) {
  auto s = cl.status(); auto& m = s.get("model");
  printf("nodes: %d | params: %.0f (%.2f MB fp32) | d=%d layers=%d heads=%d ctx=%d\n", (int)s.get("node_count").num(),
         m.get("params").num(), m.get("bytes_fp32").num() / 1e6, (int)m.get("d_model").num(), (int)m.get("layers").num(), (int)m.get("heads").num(), (int)m.get("context").num());
  for (auto& n : s.get("nodes").a) {
    printf("  node%d  layers [%d..%d]%s%s  %8.0f params  %s\n", (int)n.get("id").num(), (int)n.get("layer_lo").num(), (int)n.get("layer_hi").num(),
           n.get("holds_embeddings").b ? " +embeddings" : "", n.get("holds_head").b ? " +head" : "", n.get("params").num(), n.get("dir").s.c_str());
    if (n.get("quota_unlimited").b) printf("         quota: unlimited, fs free %.1f GB\n", n.get("filesystem_free_bytes").num() / 1e9);
    else printf("         quota: %.2f GB, model uses %.4f GB, quota free %.2f GB, fs free %.1f GB\n", n.get("quota_bytes").num() / 1e9, n.get("file_bytes").num() / 1e9, n.get("quota_free_bytes").num() / 1e9, n.get("filesystem_free_bytes").num() / 1e9);
  }
}

// grow SRC DST: write a NEW model directory that computes exactly what SRC computes but has more layers and/or a wider MLP. With --ckpt the
// checkpoint of a training run is grown as well (weights, Adam moments, step), so `train` can continue on the grown model.
static int cmd_grow(const std::string& src, const std::string& dst) {
  GrowSpec g; g.add_layers = (int)optd("--add-layers", 0); g.at = (int)optd("--at", -1); g.new_ff = (int)optd("--ff", 0); g.widen = (int)optd("--widen", 0); g.experts = (int)optd("--experts", 0); g.topk = (int)optd("--topk", 2); g.expert_group = (int)optd("--expert-group", 0); g.split = (int)optd("--split-expert", -1);
  const uint64_t seed = (uint64_t)optd("--seed", 1); const std::string ck = opt("--ckpt", ""), out_ck = opt("--out-ckpt", "");
  if (src.empty() || dst.empty() || (!g.add_layers && !g.new_ff && !g.widen && !g.experts && !g.expert_group && g.split < 0)) { fprintf(stderr, "usage: synczero grow SRC_DIR NEW_DIR [--add-layers N [--at POS]] [--ff NEW_FF] [--widen K | --experts N [--topk K] | --expert-group G | --split-expert J] [--ckpt DIR --out-ckpt DIR] [--seed S]\n"); return 1; }
  if (!ck.empty() && out_ck.empty()) { fprintf(stderr, "--ckpt needs --out-ckpt (where the grown checkpoint goes)\n"); return 1; }
  if (std::filesystem::exists(dst + "/cluster.txt")) { fprintf(stderr, "%s already holds a model: grow writes a NEW directory\n", dst.c_str()); return 1; }
  Cluster cl; cl.open(src, true);   // RAM-resident: the source is never modified
  Model m(cl.cfg, cl.resolver()); int step = 0;
  if (!ck.empty()) { step = ckpt_load(ck + "/ckpt.bin", m); if (step < 0) { fprintf(stderr, "no checkpoint in %s\n", ck.c_str()); return 1; } }
  TensorMap w, mm, vv; for (auto& [n, q] : m.p) { w[n].assign(q.w, q.w + q.n); if (!ck.empty()) { mm[n] = q.m; vv[n] = q.v; } }
  const Config nc = grown_config(cl.cfg, g);
  TensorMap gw = grow_tensors(cl.cfg, g, w, true, seed);
  { Config stored = nc; stored.split = -1; Cluster::create(dst, stored, (int)cl.nodes.size()); }
  Cluster out; out.open(dst, true); Model m2(nc, out.resolver());
  for (auto& [n, q] : m2.p) memcpy(q.w, gw.at(n).data(), q.n * sizeof(float));
  if (!ck.empty()) {
    TensorMap gm = grow_tensors(cl.cfg, g, mm, false, seed), gv = grow_tensors(cl.cfg, g, vv, false, seed);
    for (auto& [n, q] : m2.p) { q.m = std::move(gm.at(n)); q.v = std::move(gv.at(n)); }
    m2.adam_t = m.adam_t; std::filesystem::create_directories(out_ck);
    const std::string err = ckpt_save(out_ck + "/ckpt.bin", m2, step); if (!err.empty()) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
  }
  out.save();
  printf("grown model in %s: layers %d -> %d%s, ff %d -> %d, parameters %zu -> %zu%s\n", dst.c_str(), cl.cfg.layers, nc.layers,
         g.add_layers ? (" (new blocks at " + std::to_string(g.at < 0 ? cl.cfg.layers : g.at) + ".." + std::to_string((g.at < 0 ? cl.cfg.layers : g.at) + g.add_layers - 1) + ")").c_str() : "", cl.cfg.ff, nc.ff,
         count_params(cl.cfg), count_params(nc), ck.empty() ? "" : (", checkpoint at step " + std::to_string(step) + " grown into " + out_ck).c_str());
  printf("it computes exactly what %s computes; new output projections start at zero and learn from the first step\n", src.c_str());
  return 0;
}

// Where is the swarm's leader? An explicit HOST:HTTPPORT that answers wins; otherwise ask the local network, where the leader announces itself.
static std::string resolve_http(const std::string& given) {
  if (!given.empty()) {   // ANY node's API address will do: the commands that change the swarm go to the leader, which the status of whichever node answers names
    try { const Json st = Json::parse(http_call(given, "GET", "/status")); const std::string lead = st.get("master").get("address").s;
      if (!lead.empty() && lead != given) { try { http_call(lead, "GET", "/health"); return lead; } catch (std::exception&) {} }
      return given; } catch (std::exception&) {} }
  const auto m = beacon::discover(3.5);   // there is ONE swarm: whoever announces itself is its leader
  if (m.empty()) throw std::runtime_error(given.empty() ? "no swarm announced itself on this network - pass --master HOST:HTTPPORT" : "no answer from " + given + ", and no swarm announced itself on this network");
  if (m.size() > 1) { std::string l; for (auto& i : m) l += " " + i.swarm_id.substr(0, 8); throw std::runtime_error("more than one swarm announces itself on this network (" + l.substr(1) + "): there must be only one - stop the others, or pass --master HOST:HTTPPORT to choose a leader"); }
  return m[0].http_host + ":" + std::to_string(m[0].http_port);
}
// Is somebody else leading this swarm right now? A restarted master must not depose a leader the swarm elected while it was away.
static bool other_leader_alive(const std::string& mdir, const std::string& swarm_id, unsigned long& seen_term, std::string& where) {
  seen_term = 0;
  for (auto& i : beacon::discover(2.0, false)) if (i.swarm_id == swarm_id) { seen_term = i.term; where = i.ctl_host + ":" + std::to_string(i.ctl_port); return true; }
  std::ifstream f(mdir + "/master.txt"); std::string line;
  while (std::getline(f, line)) {   // the nodes this master knew: ask them who leads, then check that leader is really there
    std::istringstream ls(line); std::string k, id, h; int p = 0, e = 0; if (!(ls >> k >> id >> h >> p >> e) || k != "peer") continue;
    auto r = net::rpc(h, p, "WHO", nullptr, 300, 800); if (!r.ok) continue;
    std::istringstream rs(r.line); std::string ok, ctl, http, sw; unsigned long t = 0; rs >> ok >> t >> ctl >> http >> sw;
    seen_term = std::max(seen_term, t); const size_t c = ctl.rfind(':'); if (t == 0 || c == std::string::npos) continue;
    auto lr = net::rpc(ctl.substr(0, c), atoi(ctl.c_str() + c + 1), "WHO", nullptr, 300, 800);   // any answer, even "ERR", means it is there
    if (lr.line != "connect failed" && lr.line != "send failed" && lr.line != "recv failed") { where = ctl; return true; }
  }
  return false;
}

// A new swarm gets an owner: a key pair whose PUBLIC half goes into the swarm's state; the private half is written to `path` (mode 0600) and is never sent anywhere.
// Returns the public key (hex). Whoever holds the file can train, push to and administer the swarm.
static std::string make_owner_key(const std::string& path) {
  crypto::KeyPair k = crypto::KeyPair::generate();
  if (!auth::save_key(path, k)) throw std::runtime_error("cannot write the owner key to " + path);
  fprintf(stderr, "owner key written to %s (public key %.16s...). Whoever holds this file can train, push to and administer this swarm: keep it safe, back it up, and give it to nobody.\n"
                  "Commands that change the swarm (dtrain, push, ctl grow ...) find it there, or use --owner-key FILE / $SYNCZERO_OWNER_KEY.\n", path.c_str(), k.pk_hex().c_str());
  return k.pk_hex();
}

// ---- using the model from the command line ---------------------------------------------------------------------------------------------------------------------
// Where is the model? An explicit --node / --master (a node's API address), else the node on this machine (it remembers the port of its dashboard / API gateway in its data
// directory). There is no third way: the swarm is used by running a node of it (docs/DESIGN.md, "One swarm, one model"). Every node serves the API: nothing is special about the one you ask.
static std::string resolve_api() {
  const std::string given = opt("--node", opt("--master", ""));
  if (!given.empty()) { try { http_call(given, "GET", "/health"); return given; } catch (std::exception&) { throw std::runtime_error("no answer from " + given); } }
  const std::string home_s = os::home_dir(); const char* home = home_s.c_str(); const std::string dir = opt("--dir", std::string(home && *home ? home : ".") + "/.synczero/worker");
  { std::ifstream f(dir + "/api.port"); int p = 0; if (f >> p && p > 0) { const std::string a = "127.0.0.1:" + std::to_string(p); try { http_call(a, "GET", "/health"); return a; } catch (std::exception&) {} } }
  throw std::runtime_error("no node of the swarm is running on this machine: the swarm is used by running a node of it (synczero node --disk .. --ram .. --threads ..); or pass --node HOST:PORT, the API address a node prints when it starts (with --token if that node is not on this machine)");
}
static int api_error(int code, const std::string& body) {
  std::string msg = body; try { Json j = Json::parse(body); const std::string m = j.get("error").get("message").s; if (!m.empty()) msg = m; } catch (...) {}
  if (code < 0) fprintf(stderr, "cannot reach the swarm's API\n");
  else fprintf(stderr, "%s (HTTP %d)%s\n", msg.c_str(), code, code == 503 ? ": the model is being updated, try again in a moment" : "");
  return 1;
}
// One streamed request; the text is handed to `piece` as it arrives. chat: /v1/messages (the text is framed as "User: ... Assistant:"), else /v1/completions (continued as is).
static std::string token_header() {   // --token T / $SYNCZERO_TOKEN: a node token (synczero token); without one a request from this machine is its node's operator's
  std::string t = opt("--token", ""); if (t.empty()) if (const char* e = getenv("SYNCZERO_TOKEN")) t = e;
  return t.empty() ? "" : "Authorization: Bearer " + t + "\r\n";
}
static int stream_text(const std::string& addr, bool chat, const Json& messages_or_prompt, int max_tokens, double temp, const std::function<void(const std::string&)>& piece) {
  Json body = Json::object(); if (chat) body.set("messages", messages_or_prompt); else body.set("prompt", messages_or_prompt);
  body.set("max_tokens", max_tokens).set("temperature", temp); body.set("stream", Json::parse("true"));
  std::string err; const int code = client::post_stream(addr, chat ? "/v1/messages" : "/v1/completions", body.dump(), [&](const std::string& d) {
    if (d == "[DONE]") return false;
    Json j; try { j = Json::parse(d); } catch (...) { return true; }
    if (chat) { if (j.get("type").s == "content_block_delta") piece(j.get("delta").get("text").s); }
    else if (!j.get("choices").a.empty()) piece(j.get("choices").a[0].get("text").s);
    return true; }, &err, token_header());
  return code == 200 ? 0 : api_error(code, err);
}
// synczero ask "TEXT" [--chat] [--max-tokens 200] [--temperature 0.8] [--node HOST:PORT]    (no TEXT: it is read from standard input)
// The model is a BASE model: by default the text is continued as it is (like `sample`); --chat frames it as a conversation turn ("User: ... Assistant:").
static int cmd_ask() {
  std::string text; if (A.size() > 1 && A[1].rfind("--", 0) != 0) text = A[1]; else { std::string l; while (std::getline(std::cin, l)) text += l + "\n"; if (!text.empty() && text.back() == '\n') text.pop_back(); }
  bool chat = false; for (auto& a : A) if (a == "--chat") chat = true;
  const std::string addr = resolve_api(); Json in;
  if (chat) { in = Json::array(); in.push(Json::object().set("role", "user").set("content", text)); } else { in = Json(); in.t = Json::Str; in.s = text; fputs(text.c_str(), stdout); }
  const int rc = stream_text(addr, chat, in, (int)optd("--max-tokens", 200), optd("--temperature", 0.8), [](const std::string& s) { fputs(s.c_str(), stdout); fflush(stdout); });
  puts(""); return rc;
}
// synczero probe FILE.jsonl [--node HOST:PORT] [--log FILE] [--quiet] [--max-tokens N]: how far has the model come? Every line of FILE is a JSON object {"prompt": TEXT, "expect": [WORDS], "max_tokens": N}; the model continues the
// prompt as plain text (greedy, the raw completion endpoint: nothing is treated differently for a "question") and the probe is HIT if the continuation contains any of the words (case does not matter). A probe without
// "expect" is only shown. Prints the hits and the share; --log appends a line (time, node, hits, total) to a file, to follow the progress of a run. data/probes/general.jsonl has facts, simple language, the plain
// chat shape ("User: ... Assistant:") and questions after a context - all of it just text to continue.
// ---- islands (src/islands.hpp; EXPERIMENTAL): training over slow links ---------------------------------------------------------------------------------------------------------------------------------
static std::atomic<bool> g_islands_stop{false};
// synczero islands replay --model DIR --deltas DIR --out DIR [--islands N] [--outer-lr 1.0] [--momentum 0.5] [--stale-alpha 0.5] [--max-stale N]: apply the arrivals a coordinator kept (--keep-deltas) to the model it started from
// (a copy of it goes to --out); the same settings give the same weights as the run, bit for bit.
// synczero islands aggregate --upstream HOST:PORT [--port 7210] [--web-port W --web-data FILE [--web-code C] [--web-dir D]] [--window 5] [--allow KEY,..|--allow-any] [--coordinator-key KEY] [--key FILE]: a node of the tree
// between helpers and the swarm (src/aggregator.hpp): it takes the helpers' float32 updates, combines the ones that arrive within a window into one and pushes that upstream (to a coordinator or to another aggregator).
// TOKEN ACCOUNTS: the islands' coordinator tells the leader which work packages it integrated (batched, every two seconds): a browser is "web:ID", a native island "key:" + the start of its key.
struct EarnBatcher {
  std::mutex mu; std::map<std::string, double> pend; std::string http;
  void add(const std::string& who, double tokens) { const std::string id = who.rfind("web:", 0) == 0 ? who : (who.size() == 64 ? "key:" + who.substr(0, 16) : std::string()); if (id.empty() || !(tokens > 0)) return; std::lock_guard<std::mutex> lk(mu); pend[id] += tokens; }
  void flush() { std::map<std::string, double> out; { std::lock_guard<std::mutex> lk(mu); out.swap(pend); } if (out.empty()) return; Json c = Json::object(); for (auto& [k, v] : out) c.set(k, v);
    try { auth::admin_call(http, "/admin/credit", Json::object().set("credits", c).dump()); } catch (std::exception&) { std::lock_guard<std::mutex> lk(mu); for (auto& [k, v] : out) pend[k] += v; } }
};
static std::function<void(const std::string&, double)> make_earn(const std::string& http) {
  auto b = std::make_shared<EarnBatcher>(); b->http = http; std::thread([b] { for (;;) { std::this_thread::sleep_for(std::chrono::seconds(2)); b->flush(); } }).detach();
  return [b](const std::string& who, double tokens) { b->add(who, tokens); };
}
static std::function<std::string(const std::string&, const std::string&, const std::string&, const std::string&)> make_leader_fn(const std::string& http) {
  return [http](const std::string& method, const std::string& path, const std::string& body, const std::string& id) { return net::http_call(http, method, path, body, "x-swarm-web: " + id + "\r\ncontent-type: application/json\r\n"); };
}
static std::string swarm_text_slice(const std::string& http, size_t want, const std::string& part = "all");
static int cmd_islands_aggregate() {
  const std::string up = opt("--upstream", ""); const size_t cp = up.rfind(':'); if (up.empty() || cp == std::string::npos) { fprintf(stderr, "usage: synczero islands aggregate --upstream HOST:PORT [--port 7210] [--web-port W --web-data FILE] [--window 5] [--allow KEY,...|--allow-any]\n"); return 2; }
  const std::string uh = up.substr(0, cp), ukey = opt("--coordinator-key", ""); const int uport = atoi(up.c_str() + cp + 1);
  const std::string kf = opt("--key", auth::home_dir() + "/.synczero/aggregator.key"); crypto::KeyPair k; if (!auth::load_key(kf, k)) { std::filesystem::create_directories(std::filesystem::path(kf).parent_path()); k = crypto::KeyPair::generate(); auth::save_key(kf, k); }
  net::set_identity(k); printf("aggregator: key %s (the upstream's owner allows it with --allow %s)\n", k.pk_hex().c_str(), k.pk_hex().c_str()); fflush(stdout);
  islands::Aggregator agg([&](const std::string& line, const std::string& pl, std::string& out) { net::Reply r = net::rpc(uh, uport, line, pl.empty() ? nullptr : &pl, 5000, 900000, ukey); out = r.payload; return r.line; }, optd("--window", 5));
  agg.log = [](const std::string& m) { printf("[aggregator] %s\n", m.c_str()); fflush(stdout); };
  { std::string a = opt("--allow", ""), kk; for (size_t i = 0; i <= a.size(); i++) { if (i == a.size() || a[i] == ',') { if (kk.size() == 64) agg.allow.insert(kk); else if (!kk.empty()) { fprintf(stderr, "--allow: '%s' is not a key (64 hex characters)\n", kk.c_str()); return 2; } kk.clear(); } else kk += a[i]; } }
  agg.allow_any = has_flag("--allow-any"); agg.max_stale = (long)optd("--max-stale", 0); agg.alpha = (float)optd("--stale-alpha", 0.5);
  if (has_flag("--defer")) {   // the day / night cycle: collect all day, merge in the night window of this aggregator's time zone (docs/DAYNIGHT.md)
    agg.defer = true; agg.spool = opt("--spool", auth::home_dir() + "/.synczero/aggregator-spool"); agg.alpha = (float)optd("--stale-alpha", 0.1); agg.ckpt_s = optd("--checkpoint", 300); agg.merge_gap_s = optd("--merge-gap", 3600);
    { const time_t t0 = time(nullptr); struct tm lt, gt; os::local_time(t0, &lt); gt = lt;
#ifdef _WIN32
      gmtime_s(&gt, &t0);
#else
      gmtime_r(&t0, &gt);
#endif
      gt.tm_isdst = lt.tm_isdst; agg.tz_offset_min = (int)std::lround(difftime(mktime(&lt), mktime(&gt)) / 60.0); }   // (this computer's own time zone, unless the owner says where the region is)
    if (opt("--tz-offset", "") != "") agg.tz_offset_min = (int)(optd("--tz-offset", 0) * 60);
    if (opt("--location", "") != "") { const std::string loc = opt("--location", ""); const size_t c1 = loc.find(','); if (c1 != std::string::npos) agg.tz_offset_min = (int)std::lround(atof(loc.c_str() + c1 + 1) / 15.0) * 60; }   // (solar time: 15 degrees of longitude are one hour)
    const std::string mw = opt("--merge-window", "01:00-05:00"); int h1 = 1, m1 = 0, h2 = 5, m2 = 0; if (sscanf(mw.c_str(), "%d:%d-%d:%d", &h1, &m1, &h2, &m2) != 4) { fprintf(stderr, "--merge-window HH:MM-HH:MM (local time)\n"); return 2; }
    agg.merge_from_min = h1 * 60 + m1; agg.merge_to_min = h2 * 60 + m2;
    printf("[aggregator] deferred: it collects updates all day and merges them between %s (UTC%+.1f), spool %s\n", mw.c_str(), agg.tz_offset_min / 60.0, agg.spool.c_str());
  }
  std::string err; if (!agg.start(err)) { fprintf(stderr, "aggregator: %s\n", err.c_str()); return 1; }
  agg.plan = islands::WorkPlan(agg.config(), opt("--parts", "all"));   // --parts experts: its helpers are asked to train one expert each, in turn
  const int ls = net::listen_on(opt("--host", "0.0.0.0"), (int)optd("--port", 7210)); if (ls < 0) { perror("aggregator: listen"); return 1; }
  printf("[aggregator] helpers connect to port %d (islands: --coordinator HOST:%d); upstream %s, model at version %ld\n", net::bound_port(ls), net::bound_port(ls), up.c_str(), agg.version());
  std::unique_ptr<islands::WebDoor<islands::Aggregator>> door; std::thread web; int wls = -1;
  if (opt("--web-port", "") != "") {
    islands::WebDoorOpts wo; wo.dir = opt("--web-dir", ""); if (wo.dir.empty()) { wo.dir = (std::filesystem::path(os::exe_path()).parent_path() / "web").string(); if (!std::filesystem::exists(wo.dir + "/helper.html")) wo.dir = "web"; }
    wo.code = opt("--web-code", ""); wo.log = agg.log; if (opt("--web-data", "") != "") wo.text = load_corpus(opt("--web-data", "")); else if (opt("--swarm", "") != "") { const std::string sw = resolve_http(opt("--swarm", "")); wo.text_fn = [sw](const std::string& part) { return swarm_text_slice(sw, 2u << 20, part); }; }
    agg.allow_web = true; agg.expect = [&door] { return door ? door->active_helpers() : 1; }; door = std::make_unique<islands::WebDoor<islands::Aggregator>>(agg, wo); wls = net::listen_on(opt("--host", "0.0.0.0"), (int)optd("--web-port", 7310));
    if (wls < 0) { perror("aggregator: web port"); return 1; } printf("[aggregator] the browser helper page is on port %d\n", net::bound_port(wls)); fflush(stdout); web = std::thread([&] { door->run(wls, g_islands_stop); });
  }
  fflush(stdout); sig::block_stop_signals(); sig::on_stop([] { g_islands_stop = true; });
  std::thread srv([&] { islands::run_server(agg, ls, g_islands_stop); }); while (!g_islands_stop) std::this_thread::sleep_for(std::chrono::milliseconds(300));
  agg.stop(); srv.join(); if (web.joinable()) web.join(); printf("[aggregator] done: %ld arrivals combined into %ld upstream updates\n", agg.arrivals(), agg.pushes_upstream()); return 0;
}
static int cmd_islands_replay() {
  const std::string model = opt("--model", ""), deltas = opt("--deltas", ""), out = opt("--out", ""); if (model.empty() || deltas.empty() || out.empty()) { fprintf(stderr, "usage: synczero islands replay --model DIR (the model the run started from) --deltas DIR (its --keep-deltas) --out DIR [--islands N --outer-lr X --momentum X --stale-alpha X --max-stale N]\n"); return 2; }
  if (std::filesystem::exists(out)) { fprintf(stderr, "%s exists: the replay writes a NEW directory\n", out.c_str()); return 2; }
  std::error_code ec; std::filesystem::copy(model, out, std::filesystem::copy_options::recursive, ec); if (ec) { fprintf(stderr, "cannot copy %s: %s\n", model.c_str(), ec.message().c_str()); return 1; }
  Cluster cl; cl.open(out); Model m(cl.cfg, cl.resolver());
  islands::Coordinator co(cl.cfg, [&](const std::string& n) { return m.W(n); }, std::max(1, (int)optd("--islands", 2)), (float)optd("--outer-lr", 1.0), (float)optd("--momentum", 0.5), (float)optd("--stale-alpha", 0.5)); co.max_stale = (long)optd("--max-stale", 0);
  std::string err; const long n = islands::replay_arrivals(co, deltas, err); cl.save(); if (!err.empty()) { fprintf(stderr, "replay stopped after %ld arrivals: %s\n", n, err.c_str()); return 1; }
  printf("replayed %ld arrivals (version %ld) into %s\n", n, co.version(), out.c_str()); return 0;
}
// synczero islands serve --master HOST:PORT --islands N [--port 7200] [--host 0.0.0.0] [--allow KEY,KEY...|--allow-any] [--outer-lr 1.0] [--momentum 0.5] [--stale-alpha 0.5] [--publish-every 20] [--max-arrivals N] [--dir WORK] [--keep-deltas DIR] [--max-stale N]
static int cmd_islands_serve_holders();
static int cmd_islands_serve() {
  if (has_flag("--at-holders")) return cmd_islands_serve_holders();
  const std::string work = opt("--dir", os::home_dir() + "/.synczero/islands"), http = resolve_http(opt("--master", "")); std::filesystem::create_directories(work);
  const crypto::KeyPair* ok = auth::owner_key(); if (!ok) { fprintf(stderr, "synczero islands serve needs the owner's key (it publishes the model into the swarm): --owner-key FILE or $SYNCZERO_OWNER_KEY\n"); return 2; }
  net::set_identity(*ok);   // islands check the coordinator by the OWNER's key (--coordinator-key)
  const int N = std::max(1, (int)optd("--islands", 2)), port = (int)optd("--port", 7200); const long publish_every = (long)optd("--publish-every", 20), max_arrivals = (long)optd("--max-arrivals", 0);
  printf("islands (experimental): coordinator for %d islands; pulling the swarm's model into %s/global ...\n", N, work.c_str()); fflush(stdout);
  cmd_pull(work + "/global", http);
  Cluster cl; cl.open(work + "/global"); Model m(cl.cfg, cl.resolver());
  std::string tok; { std::ifstream f(tokenizer_file(work + "/global"), std::ios::binary); if (f) tok.assign(std::istreambuf_iterator<char>(f), {}); }
  islands::Coordinator co(cl.cfg, [&](const std::string& n) { return m.W(n); }, N, (float)optd("--outer-lr", 1.0), (float)optd("--momentum", 0.5), (float)optd("--stale-alpha", 0.5), tok);
  { std::string a = opt("--allow", ""), k; for (size_t i = 0; i <= a.size(); i++) { if (i == a.size() || a[i] == ',') { if (k.size() == 64) co.allow.insert(k); else if (!k.empty()) { fprintf(stderr, "--allow: '%s' is not a key (64 hex characters)\n", k.c_str()); return 2; } k.clear(); } else k += a[i]; } }
  co.max_stale = (long)optd("--max-stale", 0); co.allow_any = has_flag("--allow-any"); co.delta_dir = opt("--keep-deltas", ""); if (!co.delta_dir.empty()) std::filesystem::create_directories(co.delta_dir);
  co.log = [&](const std::string& msg) { printf("[islands] %s\n", msg.c_str()); fflush(stdout); std::ofstream(work + "/islands.log", std::ios::app) << (long)auth::unix_now() << " " << msg << "\n"; };
  const int ls = net::listen_on(opt("--host", "0.0.0.0"), port); if (ls < 0) { perror("islands: listen"); return 1; }
  printf("[islands] listening on port %d; coordinator key %s (islands pass it as --coordinator-key)\n", net::bound_port(ls), ok->pk_hex().c_str());
  if (!co.allow_any && co.allow.empty()) printf("[islands] nobody is allowed yet: an island prints its key when it starts; add it with --allow KEY (or --allow-any on a network you trust)\n");
  fflush(stdout); sig::block_stop_signals(); sig::on_stop([] { g_islands_stop = true; });
  std::thread srv([&] { islands::run_server(co, ls, g_islands_stop); });
  long published = 0; auto publish = [&](const char* why) {
    const long arr = co.arrivals(); if (arr == published) return; printf("[islands] publishing version %ld into the swarm (%s): the model is out of service for a moment\n", co.version(), why); fflush(stdout);
    try { std::lock_guard<std::mutex> lk(co.mutex()); cmd_push(work + "/global", http); published = arr; } catch (std::exception& e) { fprintf(stderr, "[islands] publish failed: %s\n", e.what()); } };
  while (!g_islands_stop) { std::this_thread::sleep_for(std::chrono::milliseconds(500)); const long arr = co.arrivals();
    if (publish_every > 0 && arr - published >= publish_every) publish("periodic"); if (max_arrivals > 0 && arr >= max_arrivals) break; }
  g_islands_stop = true; srv.join(); sock::close(ls); publish("final");
  printf("[islands] done: %ld arrivals, %.0f training tokens, version %ld\n", co.arrivals(), co.tokens(), co.version()); return 0;
}
// synczero islands serve --at-holders ...: the same coordinator protocol, but the outer step is applied WHERE THE SHARDS LIVE (src/dtrain.hpp, outer mode): this process keeps no model and no momentum; it queues the arrivals,
// serves pulls from the model the swarm serves (its last snapshot, every --publish-every arrivals) and runs the swarm's trainer in outer mode. Same options as without --at-holders; the model stays in service throughout.
// A slice of the swarm's own corpus for the browser helpers to train on: random places in random chunks, about `want` bytes (the chunks come from the nodes that hold them).
static std::string swarm_text_slice(const std::string& http, size_t want, const std::string& part) {
  Json j = Json::parse(http_call(http, "GET", "/data/manifest")); std::vector<data::Shard> v;
  for (auto& e : j.get("shards").a) { if (e.a.size() < 3) continue; data::Shard d; d.name = e.a[0].s; d.size = (size_t)e.a[1].num(); d.hash = e.a[2].s; if (data::valid_name(d.name) && d.size) v.push_back(d); }
  if (v.empty()) return "";
  if (part.size() > 1 && part[0] == 'e') {   // an expert: the chunks the profile says go to it (synczero experts profile --post); without a map, or without chunks for it, any chunk
    try { const Json em = Json::parse(http_call(http, "GET", "/data/expertmap")); const int want_e = atoi(part.c_str() + 1); std::vector<data::Shard> mine;
      for (auto& d : v) { const Json& c = em.get("chunks").get(d.name); if (c.a.size() >= 1 && (int)c.a[0].num() == want_e) mine.push_back(d); } if (!mine.empty()) v = mine; } catch (std::exception&) {}
  }
  std::mt19937_64 g((uint64_t)std::chrono::steady_clock::now().time_since_epoch().count()); std::string out; std::set<std::string> tried;
  for (int guard = 0; out.size() < want && guard < 64; guard++) {
    const data::Shard& sh = v[g() % v.size()]; if (!tried.insert(sh.name).second && tried.size() < v.size()) continue;
    Json req = Json::object(), arr = Json::array(); arr.push(sh.name); req.set("names", arr); Json hj = Json::parse(http_call(http, "POST", "/data/holders", req.dump()));
    data::Segment sg; sg.shard = sh.name; const size_t take = std::min(sh.size, want - out.size()); sg.off = sh.size > take ? g() % (sh.size - take + 1) : 0; sg.len = take;
    for (auto& kv : hj.o) for (auto& h : kv.second.a) sg.holders.push_back(h.s);
    std::string part, e; if (data::fetch_segment(sg, nullptr, part, e)) out += part;
  }
  return out;
}
static int cmd_islands_serve_holders() {
  const std::string work = opt("--dir", os::home_dir() + "/.synczero/islands"), http = resolve_http(opt("--master", "")); std::filesystem::create_directories(work);
  const crypto::KeyPair* ok = auth::owner_key(); if (!ok) { fprintf(stderr, "synczero islands serve needs the owner's key (it trains the swarm's model): --owner-key FILE or $SYNCZERO_OWNER_KEY\n"); return 2; }
  net::set_identity(*ok);
  const int N = std::max(1, (int)optd("--islands", 2)), port = (int)optd("--port", 7200); const long publish_every = std::max(1L, (long)optd("--publish-every", 10)), max_arrivals = (long)optd("--max-arrivals", 0);
  printf("islands (experimental), outer step at the shard holders: coordinator for %d islands\n", N); fflush(stdout);
  const std::string gdir = work + "/config"; std::filesystem::remove_all(gdir); cmd_pull(gdir, http);   // (once: the model's shape and tokenizer; the weights come from the swarm at every pull)
  Cluster cl0; cl0.open(gdir, true); const Config cfg = cl0.cfg; std::string tok; { std::ifstream f(tokenizer_file(gdir), std::ios::binary); if (f) tok.assign(std::istreambuf_iterator<char>(f), {}); }
  auto pull = [&](std::string& w) -> bool { const std::string d = work + "/pulled"; try { std::filesystem::remove_all(d); cmd_pull(d, http); Cluster cl; cl.open(d, true); Model m(cl.cfg, cl.resolver()); w = islands::pack_weights(cl.cfg, [&](const std::string& n) { return (const float*)m.W(n); }); return true; } catch (std::exception& e) { fprintf(stderr, "[islands] cannot pull the model: %s\n", e.what()); return false; } };
  islands::HolderFront front(cfg, tok, pull);
  { std::string a = opt("--allow", ""), k; for (size_t i = 0; i <= a.size(); i++) { if (i == a.size() || a[i] == ',') { if (k.size() == 64) front.allow.insert(k); else if (!k.empty()) { fprintf(stderr, "--allow: '%s' is not a key (64 hex characters)\n", k.c_str()); return 2; } k.clear(); } else k += a[i]; } }
  front.allow_any = has_flag("--allow-any"); front.max_arrivals = max_arrivals; front.delta_dir = opt("--keep-deltas", ""); if (!front.delta_dir.empty()) std::filesystem::create_directories(front.delta_dir);
  front.log = [&](const std::string& msg) { printf("[islands] %s\n", msg.c_str()); fflush(stdout); std::ofstream(work + "/islands.log", std::ios::app) << (long)auth::unix_now() << " " << msg << "\n"; };
  front.on_done = [] { DistTrainer::request_stop(); };
  front.on_earn = make_earn(http);
  front.plan = islands::WorkPlan(cfg, opt("--parts", "all"));
  if (opt("--parts", "all") == "cycle") { std::string tzs = opt("--tz-offset", ""); int tz = tzs.empty() ? 0 : (int)(atof(tzs.c_str()) * 60); if (tzs.empty()) { const time_t t0 = time(nullptr); struct tm lt, gt; os::local_time(t0, &lt); gt = lt;
#ifdef _WIN32
      gmtime_s(&gt, &t0);
#else
      gmtime_r(&t0, &gt);
#endif
      gt.tm_isdst = lt.tm_isdst; tz = (int)std::lround(difftime(mktime(&lt), mktime(&gt)) / 60.0); }
    if (opt("--location", "") != "") { const std::string loc = opt("--location", ""); const size_t c1 = loc.find(','); if (c1 != std::string::npos) tz = (int)std::lround(atof(loc.c_str() + c1 + 1) / 15.0) * 60; }
    int h1 = 1, m1 = 0, h2 = 5, m2 = 0; if (sscanf(opt("--spine-window", "01:00-05:00").c_str(), "%d:%d-%d:%d", &h1, &m1, &h2, &m2) != 4) { fprintf(stderr, "--spine-window HH:MM-HH:MM (local time)\n"); return 2; }
    const int f = h1 * 60 + m1, tt = h2 * 60 + m2; front.plan.night = [f, tt, tz] { long long m = ((long long)time(nullptr) / 60 + tz) % 1440; if (m < 0) m += 1440; return f <= tt ? (m >= f && m < tt) : (m >= f || m < tt); };
    printf("[islands] day / night: the experts are trained by day; between %s (UTC%+.1f) the router and the shared layers are re-tuned with the experts held fixed\n", opt("--spine-window", "01:00-05:00").c_str(), tz / 60.0); }
  { auto pend = std::make_shared<std::map<std::string, std::pair<long, double>>>(); auto pmu = std::make_shared<std::mutex>(); auto last = std::make_shared<double>(0);   // the parts' versions at the leader: told every few seconds, in one call
    front.plan.on_credit = [pend, pmu, last, http](const std::string& part, double tokens) { std::map<std::string, std::pair<long, double>> out; { std::lock_guard<std::mutex> lk(*pmu); auto& e = (*pend)[part]; e.first++; e.second += tokens;
        const double now = (double)std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); if (now - *last < 5) return; *last = now; out.swap(*pend); }
      Json parts = Json::object(); for (auto& [k, v] : out) parts.set(k, Json::object().set("updates", (double)v.first).set("tokens", v.second)); const std::string body = Json::object().set("parts", parts).dump(); std::thread([http, body] { try { auth::admin_call(http, "/admin/partver", body); } catch (std::exception&) {} }).detach(); }; }   // --parts experts: the islands are asked to train one expert each, in turn
  front.window_s = optd("--batch-window", has_flag("--lazy") ? 3.0 : 0.0); front.alpha = (float)optd("--stale-alpha", 0.5); front.max_stale = (long)optd("--max-stale", 0);   // (batching: see HolderFront; the browser door uses it by default)
  const int ls = net::listen_on(opt("--host", "0.0.0.0"), port); if (ls < 0) { perror("islands: listen"); return 1; }
  printf("[islands] listening on port %d; coordinator key %s (islands pass it as --coordinator-key)\n", net::bound_port(ls), ok->pk_hex().c_str());
  if (!front.allow_any && front.allow.empty()) printf("[islands] nobody is allowed yet: an island prints its key when it starts; add it with --allow KEY (or --allow-any on a network you trust)\n");
  fflush(stdout); sig::block_stop_signals(); sig::on_stop([] { g_islands_stop = true; DistTrainer::request_stop(); });
  std::thread srv([&] { islands::run_server(front, ls, g_islands_stop); });
  std::atomic<bool> trainer_up{false}; std::thread web_thread; int web_ls = -1; std::unique_ptr<islands::WebDoor<islands::HolderFront>> door;
  if (opt("--web-port", "") != "") {
    islands::WebDoorOpts wo; wo.dir = opt("--web-dir", ""); if (wo.dir.empty()) { wo.dir = (std::filesystem::path(os::exe_path()).parent_path() / "web").string(); if (!std::filesystem::exists(wo.dir + "/helper.html")) wo.dir = "web"; }
    wo.code = opt("--web-code", ""); wo.log = front.log; const std::string wd = opt("--web-data", ""); if (!wd.empty()) wo.text = load_corpus(wd); else wo.text_fn = [http](const std::string& part) { return swarm_text_slice(http, 2u << 20, part); };
    wo.trainer_running = [&] { return trainer_up.load(); }; wo.leader_fn = make_leader_fn(http);
    wo.nodes_fn = [http] { Json st = Json::parse(http_call(http, "GET", "/status")); std::string o = "["; for (auto& n : st.get("nodes").a) { if (n.get("lat").is_null() || n.get("lon").is_null() || (n.get("lat").num() == 0 && n.get("lon").num() == 0 && n.get("place").s.empty())) continue; char b[64]; snprintf(b, sizeof b, "%s{\"lat\":%.1f,\"lon\":%.1f,\"place\":\"", o.size() > 1 ? "," : "", n.get("lat").num(), n.get("lon").num()); std::string pl = n.get("place").s; for (auto& c : pl) if (c == '"' || c == '\\' || (unsigned char)c < 32) c = ' '; o += b + pl + "\"}"; } return o + "]"; };
    front.expect = [&door] { return door ? door->active_helpers() : 1; };
    front.allow_web = true; door = std::make_unique<islands::WebDoor<islands::HolderFront>>(front, wo); web_ls = net::listen_on(opt("--host", "0.0.0.0"), (int)optd("--web-port", 7300));
    if (web_ls < 0) { perror("islands: web port"); return 1; }
    printf("[islands] the browser helper page is on port %d: open http://THIS-COMPUTER:%d/helper%s in a browser (page files from %s; %zu bytes of training text)\n", net::bound_port(web_ls), net::bound_port(web_ls), wo.code.empty() ? "" : ("?code=" + wo.code).c_str(), wo.dir.c_str(), wo.text.size()); fflush(stdout);
    if (wo.text.empty() && !wo.text_fn) printf("[islands] warning: no training text for browsers\n");
    web_thread = std::thread([&] { door->run(web_ls, g_islands_stop); });
  }
  DTrainOpts o; o.master = http; o.steps = 0; o.ram = true; o.snapshot_every = (int)publish_every; o.outer = &front; o.outer_p = islands::OuterParams{(float)optd("--outer-lr", 1.0), (float)optd("--momentum", 0.5), (float)optd("--stale-alpha", 0.5), N, (long)optd("--max-stale", 0)}; o.trainer = "islands";
  int rc = 0;
  if (!has_flag("--lazy")) { trainer_up = true; rc = DistTrainer(o).run(); trainer_up = false; }
  else {   // LAZY (the node starts this by itself): the door is open all the time, the trainer in outer mode runs only while browser helpers are there, and the swarm's normal training waits for it (the node's supervisor reads /h/stats)
    const double idle_s = optd("--idle-s", 180); std::atomic<bool> running{false}; double started = 0;
    front.set_open(false); printf("[islands] waiting for helpers; the swarm trains by itself until one opens the page\n"); fflush(stdout);
    std::thread watch([&] { while (!g_islands_stop) { std::this_thread::sleep_for(std::chrono::milliseconds(500)); if (running && islands::WebDoor<islands::HolderFront>::clock_s() - started > 8 && door && door->last_activity() > 0 && islands::WebDoor<islands::HolderFront>::clock_s() - door->last_activity() > idle_s) { printf("[islands] no helper for %.0f s: the trainer in outer mode ends and the swarm's own training goes on\n", idle_s); fflush(stdout); DistTrainer::request_stop(); started = 1e18; } } });
    while (!g_islands_stop) {
      std::this_thread::sleep_for(std::chrono::milliseconds(500)); if (!door || door->active_helpers() == 0) continue;
      try { const Json st = Json::parse(http_call(http, "GET", "/status")); if (!st.get("life").get("train_intent").b) continue; } catch (std::exception&) { continue; }   // (the owner turned training off: helpers wait)
      printf("[islands] a helper is here: the trainer in outer mode starts (the swarm's own training steps aside)\n"); fflush(stdout);
      running = true; started = islands::WebDoor<islands::HolderFront>::clock_s(); trainer_up = true; front.set_open(true); rc = DistTrainer(o).run(); trainer_up = false; running = false; front.set_open(false);
      if (!g_islands_stop) std::this_thread::sleep_for(std::chrono::seconds(5));   // (a refusal - another trainer still runs - is tried again)
    }
    g_islands_stop = true; if (watch.joinable()) watch.join();
  }
  front.shutdown(); g_islands_stop = true; srv.join(); if (web_thread.joinable()) { web_thread.join(); sock::close(web_ls); } sock::close(ls);
  printf("[islands] done: %ld arrivals, %.0f training tokens, version %ld\n", front.arrivals(), front.tokens(), front.version()); return rc;
}
// synczero island --coordinator HOST:PORT --data FILE_OR_DIR [--id NAME] [--local-steps 25] [--rounds 0] [--batch 4] [--lr 3e-3] [--f32] [--coordinator-key KEY] [--key FILE] [--delay-ms N]
static int cmd_island() {
  islands::IslandOpts o; const std::string co = opt("--coordinator", "127.0.0.1:7200"); const size_t cp = co.rfind(':'); if (cp == std::string::npos) { fprintf(stderr, "--coordinator HOST:PORT\n"); return 2; }
  o.host = co.substr(0, cp); o.port = atoi(co.c_str() + cp + 1); o.data = opt("--data", ""); if (opt("--swarm-data", "") != "") { const std::string sw = resolve_http(opt("--swarm-data", "")); o.text_fn = [sw](const std::string& part) { return swarm_text_slice(sw, 2u << 20, part); }; } if (o.data.empty() && !o.text_fn) { fprintf(stderr, "synczero island needs --data FILE_OR_DIR: the text this island trains on\n"); return 2; }
  o.id = opt("--id", "island-" + net::random_id().substr(0, 6)); o.local_steps = (int)optd("--local-steps", 25); o.rounds = (int)optd("--rounds", 0); o.batch = (int)optd("--batch", 4); o.lr = (float)optd("--lr", 3e-3); o.delay_ms = (int)optd("--delay-ms", 0); o.round_seconds = optd("--round-seconds", 0); o.q8 = false;   /* (training is float32 everywhere: --f32 is accepted and means what is always done) */ o.coordinator_key = opt("--coordinator-key", "");
  const std::string kf = opt("--key", os::home_dir() + "/.synczero/island.key"); crypto::KeyPair k; if (!auth::load_key(kf, k)) { std::filesystem::create_directories(std::filesystem::path(kf).parent_path()); k = crypto::KeyPair::generate(); auth::save_key(kf, k); }
  net::set_identity(k); printf("island %s: key %s (the owner of the coordinator allows it with --allow %s)\n", o.id.c_str(), k.pk_hex().c_str(), k.pk_hex().c_str()); fflush(stdout);
  sig::block_stop_signals(); sig::on_stop([] { g_islands_stop = true; }); o.stop = &g_islands_stop; o.say = [](const std::string& m) { printf("[island] %s\n", m.c_str()); fflush(stdout); };
  const int n = islands::run_island(o); printf("[island] %d rounds done\n", n < 0 ? 0 : n); return n < 0 ? 1 : 0;
}
// synczero int8 gate [--master HOST:PORT] [--owner-key FILE] [--windows 120] [--max-gap 0.01] [--data FILE] [--enable]: the int8 quality gate (docs/DAYNIGHT.md). Pulls the swarm's float32 model (its last snapshot), measures how well it
// predicts text in float32 and then through its int8 copy (what the nodes serve), and tells the leader whether this version's int8 copy may be served: it may if its bits per byte are at most --max-gap (relative, default 1%) worse.
// With --enable the gate is switched on afterwards: from then on only approved int8 copies are served (the last approved one, or float32, answers until the next is).
static int cmd_int8_gate() {
  const std::string http = resolve_http(opt("--master", "")), dir = opt("--dir", auth::home_dir() + "/.synczero/int8gate"); const int nwin = std::max(10, (int)optd("--windows", 120)); const double max_gap = optd("--max-gap", 0.01);
  try {
    std::filesystem::remove_all(dir); if (cmd_pull(dir, http) != 0) return 1; const long version = g_pulled_version;
    Cluster cl; cl.open(dir); auto tk = load_tokenizer(tokenizer_file(dir)); Model m(cl.cfg, cl.resolver());
    std::string data = opt("--data", "") != "" ? load_corpus(opt("--data", "")) : swarm_text_slice(http, 1u << 20); const int T = cl.cfg.ctx; const size_t span = tk ? (size_t)bpe::span_bytes(T) : (size_t)T + 1;
    if (data.size() < 2 * span) { fprintf(stderr, "int8 gate: not enough text to measure with (%zu bytes): the swarm needs a corpus (synczero data add FILE) or --data FILE\n", data.size()); return 1; }
    std::vector<int> s(T + 1); const size_t room = data.size() - span - 1;
    auto bpb = [&]() { double nats = 0, bytes = 0; for (int i = 0; i < nwin; i++) { const size_t st = nwin > 1 ? room * i / (nwin - 1) : 0;
        if (tk) { const size_t cov = bpe::window_tokens(*tk, std::string_view(data).substr(st ? st - 1 : 0, span), st > 0, (size_t)T + 1, s); bytes += (double)(cov - tk->bytes_of[s[0]].size()); } else { for (int k = 0; k <= T; k++) s[k] = (unsigned char)data[st + k]; bytes += T; }
        nats += m.fwd_bwd(s.data(), T, 0.f) * T; }
      return nats / bytes / std::log(2.0); };
    const double f = bpb(); m.enable_int8(); const double q = bpb(); const double gap = f > 0 ? (q - f) / f : 0; const bool ok = gap <= max_gap;
    printf("int8 gate, version %ld: float32 %.4f bits per byte, int8 %.4f (%+.2f%%; limit %+.2f%%): %s\n", version, f, q, 100 * gap, 100 * max_gap, ok ? "APPROVED" : "REJECTED");
    char b[300]; snprintf(b, sizeof b, "{\"version\":%ld,\"ok\":%s,\"f32_bpb\":%.6f,\"int8_bpb\":%.6f,\"gap\":%.6f}", version, ok ? "true" : "false", f, q, gap);
    auth::admin_call(http, "/admin/int8gate", b); if (has_flag("--enable")) auth::admin_call(http, "/admin/int8gate", "{\"mode\":\"on\"}");
    std::filesystem::remove_all(dir); return 0;
  } catch (std::exception& e) { fprintf(stderr, "int8 gate: %s\n", e.what()); return 1; }
}
// synczero experts profile [--master HOST:PORT] [--owner-key FILE] [--windows 60] [--chunks 200] [--chunk-windows 2] [--top 8] [--post]: what is each expert expert in (docs/EXPERTS.md). Pulls the swarm's model and runs windows of its corpus through it
// (forward only), counting what the router does. Prints, per expert, its share of the load and the tokens it is the favourite for; per chunk of the corpus the expert it goes to most. --post tells the leader (the dashboard shows
// it, and the islands that train an expert get the chunks that go to it).
static int cmd_experts_profile() {
  const std::string http = resolve_http(opt("--master", "")), dir = opt("--dir", auth::home_dir() + "/.synczero/expertprofile"); const int cw = std::max(1, (int)optd("--chunk-windows", 2)), maxchunks = std::max(1, (int)optd("--chunks", 200)), top = std::max(1, (int)optd("--top", 8));
  try {
    std::filesystem::remove_all(dir); if (cmd_pull(dir, http) != 0) return 1; const long version = g_pulled_version; Cluster cl; cl.open(dir); auto tk = load_tokenizer(tokenizer_file(dir)); Model m(cl.cfg, cl.resolver());
    if (!cl.cfg.moe()) { fprintf(stderr, "this swarm's model has no experts (grow it with: ctl grow --experts N)\n"); return 1; }
    const int T = cl.cfg.ctx, E = cl.cfg.experts; const size_t span = tk ? (size_t)bpe::span_bytes(T) : (size_t)T + 1;
    Json mf = Json::parse(http_call(http, "GET", "/data/manifest")); std::vector<data::Shard> v;
    for (auto& e : mf.get("shards").a) { if (e.a.size() < 3) continue; data::Shard d; d.name = e.a[0].s; d.size = (size_t)e.a[1].num(); d.hash = e.a[2].s; if (data::valid_name(d.name) && d.size >= span + 8) v.push_back(d); }
    if (v.empty()) { fprintf(stderr, "no corpus chunks to look at (synczero data add FILE)\n"); return 1; }
    std::vector<data::Shard> pick; for (int i = 0; i < maxchunks && i < (int)v.size(); i++) pick.push_back(v[(size_t)i * v.size() / std::min((size_t)maxchunks, v.size())]);
    Json hreq = Json::object(), names = Json::array(); for (auto& d : pick) names.push(d.name); hreq.set("names", names); Json hj = Json::parse(http_call(http, "POST", "/data/holders", hreq.dump()));
    std::mt19937_64 rng(12345); ExpertProfile gp; gp.init(E, cl.cfg.topk); Json chunks = Json::object(); std::vector<int> s(T + 1); int nch = 0;
    for (auto& d : pick) {
      ExpertProfile cp; cp.init(E, cl.cfg.topk); data::Segment sg; sg.shard = d.name; for (auto& h : hj.get(d.name).a) sg.holders.push_back(h.s); if (sg.holders.empty()) continue;
      for (int k = 0; k < cw; k++) {
        sg.off = (size_t)(rng() % (d.size - span)); sg.len = span; std::string part, err; if (!data::fetch_segment(sg, nullptr, part, err)) break;
        if (tk) { bpe::window_tokens(*tk, std::string_view(part), false, (size_t)T + 1, s); } else for (int i = 0; i <= T; i++) s[i] = (unsigned char)part[i];
        cp.add_window(m, s.data(), T);
      }
      if (cp.total <= 0) continue; nch++; double sh = 0; const int b = best_expert(cp.shares(), &sh); chunks.set(d.name, Json::array().push((double)b).push(std::round(sh * 1000) / 1000));
      for (int e = 0; e < E; e++) gp.slots[e] += cp.slots[e]; gp.total += cp.total; for (auto& [t, c] : cp.tok) { auto& g = gp.tok[t]; if (g.empty()) g.assign(E, 0.0); for (int e = 0; e < E; e++) g[e] += c[e]; }
    }
    auto show = [&](int id) { std::string o = tk && id < (int)tk->bytes_of.size() ? tk->token_bytes(id) : std::string(1, (char)id); std::string r; for (unsigned char ch : o) { if (ch == '\n') r += "\\n"; else if (ch == ' ') r += "_"; else if (ch < 32 || ch > 126) r += "."; else r += (char)ch; } return r; };
    Json ex = Json::array(); const auto sh = gp.shares(); printf("expert profile of version %ld: %d chunks, %.0f token slots, balance %.2f (1.0 = even)\n", version, nch, gp.total, gp.balance());
    for (int e = 0; e < E; e++) { Json tops = Json::array(); std::string line; for (auto& f : gp.favourites(e, top, 4)) { tops.push(show(f.first)); line += " " + show(f.first); }
      ex.push(Json::object().set("id", (double)e).set("share", std::round(sh[e] * 10000) / 10000).set("top", tops)); printf("  expert %d  %5.1f%%  favourite tokens:%s\n", e, 100 * sh[e], line.c_str()); }
    Json tokens = Json::object(); { std::vector<std::pair<double, int>> cnt; for (auto& [t, c] : gp.tok) { double n = 0; for (double x : c) n += x; cnt.push_back({n, t}); } std::sort(cnt.begin(), cnt.end(), std::greater<std::pair<double, int>>()); if (cnt.size() > 3000) cnt.resize(3000);
      for (auto& [n, t] : cnt) { Json sh3 = Json::array(); for (int e = 0; e < E; e++) sh3.push(std::round(gp.tok[t][e] / n * 1000) / 1000); tokens.set(std::to_string(t), sh3); } }   // (the commonest tokens: how their slots spread over the experts - what the gateway adds up for a prompt)
    if (has_flag("--post")) { Json body = Json::object().set("version", (double)version).set("at", (double)auth::unix_now()).set("balance", gp.balance()).set("experts", ex).set("chunks", chunks).set("tokens", tokens); const Json r = Json::parse(auth::admin_call(http, "/admin/expertmap", body.dump())); printf("posted to the leader: %s\n", r.dump().c_str()); }
    std::filesystem::remove_all(dir); return 0;
  } catch (std::exception& e) { fprintf(stderr, "experts profile: %s\n", e.what()); return 1; }
}
static int cmd_probe() {
  const std::string file = A.size() > 1 && A[1].rfind("--", 0) != 0 ? A[1] : ""; if (file.empty()) { fprintf(stderr, "usage: synczero probe FILE.jsonl [--node HOST:PORT] [--log FILE] [--quiet]\n"); return 2; }
  std::ifstream in(file); if (!in) { fprintf(stderr, "cannot read %s\n", file.c_str()); return 1; } const std::string addr = resolve_api(); const bool quiet = has_flag("--quiet");
  auto lower = [](std::string x) { for (auto& c : x) c = (char)tolower((unsigned char)c); return x; };
  std::string line; int total = 0, scored = 0, hits = 0; std::map<std::string, std::pair<int, int>> by_kind;
  while (std::getline(in, line)) {
    if (line.empty()) continue; Json p; try { p = Json::parse(line); } catch (std::exception&) { fprintf(stderr, "not JSON: %s\n", line.substr(0, 60).c_str()); return 1; }
    const std::string prompt = p.get("prompt").s; if (prompt.empty()) continue; const int mt = (int)p.get("max_tokens").num(optd("--max-tokens", 24)); std::string out;
    Json pj; pj.t = Json::Str; pj.s = prompt; if (stream_text(addr, false, pj, mt, 0.0, [&](const std::string& s) { out += s; }) != 0) return 1;
    total++; std::vector<std::string> exp; if (p.get("expect").t == Json::Str) exp.push_back(p.get("expect").s); else for (auto& e : p.get("expect").a) exp.push_back(e.s);
    bool hit = false; const std::string lo = lower(out); for (auto& e : exp) if (!e.empty() && lo.find(lower(e)) != std::string::npos) hit = true;
    const std::string kind = p.get("kind").s.empty() ? "other" : p.get("kind").s;
    if (!exp.empty()) { scored++; hits += hit; by_kind[kind].second++; by_kind[kind].first += hit; }
    if (!quiet) { std::string a = prompt, b = out; for (auto& c : a) if (c == '\n') c = '|'; for (auto& c : b) if (c == '\n') c = '|'; if (a.size() > 60) a = "..." + a.substr(a.size() - 57); if (b.size() > 50) b.resize(50);
      printf("  %s  %-62s -> %s\n", exp.empty() ? "  " : hit ? "ok" : "--", a.c_str(), b.c_str()); }
  }
  std::string kinds; for (auto& [k, v] : by_kind) kinds += (kinds.empty() ? "" : ", ") + k + " " + std::to_string(v.first) + "/" + std::to_string(v.second);
  printf("probes: %d of %d hit (%.0f%%)%s%s   [%d shown without a check]\n", hits, scored, scored ? 100.0 * hits / scored : 0.0, kinds.empty() ? "" : " - ", kinds.c_str(), total - scored);
  if (has_flag("--log")) {} const std::string lf = opt("--log", ""); if (!lf.empty()) { std::ofstream o(lf, std::ios::app); o << "{\"time\":" << (long)auth::unix_now() << ",\"node\":\"" << addr << "\",\"file\":\"" << file << "\",\"hits\":" << hits << ",\"scored\":" << scored << "}\n"; }
  return 0;
}
// synczero chat [--max-tokens 200] [--temperature 0.8] [--node HOST:PORT]: a conversation in the terminal (/quit, /reset, /temp T, /max N).
static int cmd_chat() {
  const std::string addr = resolve_api(); Json messages = Json::array(); double temp = optd("--temperature", 0.8); int maxt = (int)optd("--max-tokens", 200); const bool tty = os::is_tty(0);
  if (tty) printf("chatting with the swarm through %s\n(a small BASE model: it continues text, it does not follow instructions. /quit to leave, /reset to forget, /temp T, /max N)\n", addr.c_str());
  std::string line;
  for (;;) {
    if (tty) { fputs("you> ", stdout); fflush(stdout); }
    if (!std::getline(std::cin, line)) break;
    if (line.empty()) continue;
    if (line == "/quit" || line == "/exit") break;
    if (line == "/reset") { messages = Json::array(); puts("(conversation forgotten)"); continue; }
    if (line.rfind("/temp ", 0) == 0) { temp = atof(line.c_str() + 6); continue; }
    if (line.rfind("/max ", 0) == 0) { maxt = std::max(1, atoi(line.c_str() + 5)); continue; }
    Json next = messages; next.push(Json::object().set("role", "user").set("content", line));
    std::string reply; if (tty) fputs("swarm> ", stdout);
    const int rc = stream_text(addr, true, next, maxt, temp, [&](const std::string& s) { reply += s; fputs(s.c_str(), stdout); fflush(stdout); });
    puts(""); if (rc != 0) continue;   // (the error was printed; the turn is not remembered)
    messages = next; messages.push(Json::object().set("role", "assistant").set("content", reply));
  }
  return 0;
}


// ---- `synczero` with no arguments (or `synczero setup`): become a node of the swarm by answering a few questions ---------------------------------------------------------------------------
// For someone who does not know the command line: the program says what a node is, asks what this machine may give (disk, RAM, CPU threads: always explicit, never more than said), finds the swarm on the
// network or asks where it is - or offers to create one - writes the answers down (~/.synczero/node.conf) and starts the node. Next time `synczero` alone starts the same node without asking;
// `synczero setup` asks again.
static std::string conf_path() { return auth::home_dir() + "/.synczero/node.conf"; }
static std::string trim(const std::string& s) { size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n"); return a == std::string::npos ? "" : s.substr(a, b - a + 1); }
static bool read_conf(std::vector<std::string>& args, std::string& when) {
  std::ifstream f(conf_path()); if (!f) return false; std::string line; args.clear(); when.clear();
  while (std::getline(f, line)) { line = trim(line); if (line.empty()) continue; if (line[0] == '#') { if (line.rfind("# made ", 0) == 0) when = line.substr(7); continue; } args.push_back(line); }
  return !args.empty() && args[0] == "node";
}
static bool write_conf(const std::vector<std::string>& args) {
  std::error_code ec; std::filesystem::create_directories(auth::home_dir() + "/.synczero", ec); std::ofstream f(conf_path()); if (!f) return false;
  char when[40] = ""; time_t t = time(nullptr); struct tm tmv; if (os::local_time(t, &tmv)) strftime(when, sizeof when, "%Y-%m-%d %H:%M", &tmv);
  f << "# synczero: the settings of this machine's node (made by `synczero setup`; `synczero` alone starts it, `synczero setup` asks again). One argument per line.\n# made " << when << "\n";
  // (a path is saved ABSOLUTE: `synczero` alone must start the same node from any folder, not only from the one it was first started in)
  static const std::set<std::string> kPathFlags = {"--dir", "--tokenizer", "--backup-dir", "--owner-key", "--ram-dir", "--feed-python"};
  for (size_t i = 0; i < args.size(); i++) { std::string a = args[i]; if (i > 0 && kPathFlags.count(args[i - 1]) && !a.empty() && a.rfind("--", 0) != 0) { std::error_code e2; const std::filesystem::path ab = std::filesystem::absolute(a, e2); if (!e2) a = ab.lexically_normal().string(); } f << a << "\n"; }
  return (bool)f;
}
static std::string line_of(const std::vector<std::string>& args) { std::string s = "synczero"; for (auto& a : args) s += " " + (a.find(' ') == std::string::npos ? a : "'" + a + "'"); return s; }

// ---- `synczero service install|uninstall|status|run`: the node starts by itself and comes back after a crash --------------------------------------------------------------------------------
// install: Linux - a systemd USER unit (~/.config/systemd/user/synczero.service: runs the program without arguments, i.e. the node set up with `synczero setup`; Restart=on-failure); it starts when the
// user logs in, or at boot after `sudo loginctl enable-linger $USER`. Windows - a scheduled task at logon that runs `synczero.exe service run`. run: a small supervisor (the same on every system, it is
// what the Windows task runs): starts the node, passes a stop signal on to it, and starts it again after a crash (10 s, then doubling to 5 minutes; a node that ran for 10 minutes starts the count again).
static std::string service_program() {   // the program to run: the installed launcher of a release (an update replaces it, the service keeps pointing at it), else this program
  const std::string root = update::install_root();
#ifdef _WIN32
  if (!root.empty()) return root + "\\synczero.exe";
#else
  if (!root.empty()) return root + "/synczero";
#endif
  return os::exe_path();
}
static int service_run() {
  sig::block_stop_signals(); static std::atomic<bool> stopping{false}; static std::atomic<long> child{0};
  sig::on_stop([] { stopping = true; const long c = child.load(); if (c > 0) os::stop(c); });
  const std::string prog = service_program(); const std::string log = auth::home_dir() + "/.synczero/service.log"; std::error_code ec; std::filesystem::create_directories(auth::home_dir() + "/.synczero", ec);
  int delay = 10; fprintf(stderr, "synczero service: keeping %s running (log: %s)\n", prog.c_str(), log.c_str());
  while (!stopping) {
    os::SpawnOpts o; o.log_file = log; const auto t0 = std::chrono::steady_clock::now(); logrotate::rotate_if_big(log); const long pid = os::spawn(prog, {prog}, o); int rc = -1;
    if (pid < 0) fprintf(stderr, "synczero service: cannot start %s\n", prog.c_str()); else { child = pid; const char* ce = getenv("SYNCZERO_LOG_CHECK_S"); const int every = std::max(1, ce ? atoi(ce) : 30) * 2; for (int tick = 0; !os::reap(pid, &rc); tick++) { std::this_thread::sleep_for(std::chrono::milliseconds(500)); if (tick % every == every - 1) logrotate::rotate_if_big(log); } child = 0; }
    if (stopping || rc == 0) return stopping ? 0 : rc;   // (stopped, or the node ended on purpose)
    const double ran = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); if (ran > 600) delay = 10;
    fprintf(stderr, "synczero service: the node ended with code %d after %.0f s; starting it again in %d s\n", rc, ran, delay);
    for (int i = 0; i < delay * 2 && !stopping; i++) std::this_thread::sleep_for(std::chrono::milliseconds(500));
    delay = std::min(300, delay * 2);
  }
  return 0;
}
static int service_cmd(const std::string& what) {
  std::string out; const std::string prog = service_program();
  if (what == "run") return service_run();
  if (what != "install" && what != "uninstall" && what != "status") { fprintf(stderr, "usage: synczero service install | uninstall | status\n  install: the node of this machine (set up with `synczero setup`) starts by itself when you log in and is started again after a crash\n"); return 2; }
#ifdef _WIN32
  if (what == "install") {
    std::vector<std::string> a; std::string when; if (!read_conf(a, when)) { fprintf(stderr, "no node is set up here yet: run `synczero` once (it asks a few questions), then `synczero service install`\n"); return 1; }
    if (!update::run({"schtasks", "/Create", "/TN", "synczero", "/SC", "ONLOGON", "/TR", "\"" + prog + "\" service run", "/F"}, &out)) { fprintf(stderr, "cannot create the scheduled task: %s\n", out.c_str()); return 1; }
    update::run({"schtasks", "/Run", "/TN", "synczero"}, &out);
    printf("installed: a scheduled task \"synczero\" starts the node when you log in, and again after a crash (log: %s)\nstop it: synczero service uninstall\n", (auth::home_dir() + "/.synczero/service.log").c_str()); return 0;
  }
  if (what == "uninstall") { update::run({"schtasks", "/End", "/TN", "synczero"}, &out); const bool ok = update::run({"schtasks", "/Delete", "/TN", "synczero", "/F"}, &out); printf("%s\n", ok ? "removed: the node no longer starts by itself (a running one is stopped)" : ("nothing to remove: " + out).c_str()); return ok ? 0 : 1; }
  update::run({"schtasks", "/Query", "/TN", "synczero"}, &out); printf("%s\n", out.c_str()); return 0;
#else
  const std::string unit_dir = auth::home_dir() + "/.config/systemd/user", unit = unit_dir + "/synczero.service";
  if (!update::run({"systemctl", "--user", "--version"}, &out)) { fprintf(stderr, "systemd is not available here (systemctl --user failed). `synczero service run` does the same job in a terminal or from cron: it starts the node and starts it again after a crash.\n"); return 1; }
  if (what == "install") {
    std::vector<std::string> a; std::string when; if (!read_conf(a, when)) { fprintf(stderr, "no node is set up here yet: run `synczero` once (it asks a few questions), then `synczero service install`\n"); return 1; }
    std::error_code ec; std::filesystem::create_directories(unit_dir, ec);
    { std::ofstream f(unit); if (!f) { fprintf(stderr, "cannot write %s\n", unit.c_str()); return 1; }
      f << "[Unit]\nDescription=synczero node (a computer of the swarm)\nAfter=network-online.target\nWants=network-online.target\n\n[Service]\nExecStart=" << prog << "\nRestart=on-failure\nRestartSec=10\nKillSignal=SIGTERM\nTimeoutStopSec=300\n\n[Install]\nWantedBy=default.target\n"; }
    update::run({"systemctl", "--user", "daemon-reload"}, &out);
    if (!update::run({"systemctl", "--user", "enable", "--now", "synczero.service"}, &out)) { fprintf(stderr, "cannot start the service: %s\n", out.c_str()); return 1; }
    printf("installed: %s\nthe node runs now, starts when you log in, and is started again after a crash.\nTo start it at BOOT without logging in: sudo loginctl enable-linger $USER\nlook: synczero service status | journalctl --user -u synczero -f      remove: synczero service uninstall\n", unit.c_str()); return 0;
  }
  if (what == "uninstall") { update::run({"systemctl", "--user", "disable", "--now", "synczero.service"}, &out); std::error_code ec; const bool had = std::filesystem::remove(unit, ec); update::run({"systemctl", "--user", "daemon-reload"}, &out); printf("%s\n", had ? "removed: the node no longer starts by itself (a running one is stopped)" : "nothing to remove"); return 0; }
  update::run({"systemctl", "--user", "status", "synczero.service", "--no-pager"}, &out); printf("%s\n", out.c_str()); return 0;
#endif
}
static size_t mem_total_bytes() { return os::mem_total_bytes(); }
// Returns the arguments of `synczero node ...` that the person chose (empty: nothing to start). `in` is where the answers come from (a terminal, or a pipe in the tests).
static std::vector<std::string> quick_join(const std::string& target, bool helper = false);
static std::vector<std::string> interactive_setup(std::istream& in, bool tty) {
  auto ask = [&](const std::string& q, const std::string& def) -> std::string {
    printf("%s%s%s: ", q.c_str(), def.empty() ? "" : " [", def.empty() ? "" : (def + "]").c_str()); fflush(stdout);
    std::string l; if (!std::getline(in, l)) { printf("\n(no more answers)\n"); throw std::runtime_error("setup cancelled"); }
    l = trim(l); if (!tty) printf("%s\n", l.c_str()); return l.empty() ? def : l; };
  auto yes = [&](const std::string& q, bool def) { for (;;) { const std::string a = ask(q + (def ? " (y/n)" : " (y/n)"), def ? "y" : "n"); if (a[0] == 'y' || a[0] == 'Y') return true; if (a[0] == 'n' || a[0] == 'N') return false; printf("  please answer y or n\n"); } };
  auto size_ok = [&](const std::string& s, const char* what) -> bool { const size_t v = parse_size(s); if (v == 0) { printf("  '%s' is not a size for the %s: write it like 8G, 500M or 2T\n", s.c_str(), what); return false; } return true; };
  // First look for a swarm on this network: if there is exactly one, joining it is ONE question (what this computer may use is taken from the computer); answer n for the full questions.
  { printf("\nsynczero - a language model that lives on many computers\n\nLooking for a swarm on this network (a few seconds)...\n"); fflush(stdout);
    const auto seen = beacon::discover(4.0, false);
    if (seen.size() == 1) {
      const std::string addr = seen[0].ctl_host + ":" + std::to_string(seen[0].ctl_port);
      printf("Found the swarm (%.8s): its leader is at %s.\n", seen[0].swarm_id.c_str(), addr.c_str());
      if (yes("Join it with what this computer suggests (half of its CPU threads, half of its memory, half of the free disk; it never uses more)? n = let me choose", true)) { std::vector<std::string> q = quick_join(addr); if (!q.empty()) return q; }
    } else if (seen.size() > 1) printf("More than one swarm announces itself on this network: there must be only one.\n");
    else printf("No swarm announces itself on this network.\n");
    printf("\n"); }
  printf("\nsynczero - a language model that lives on many computers\n\n"
         "This computer can become a NODE of the swarm. A node keeps a part of the model on its disk, computes with some of its CPU threads and answers requests. You decide how much of this\n"
         "machine it may use; it will never use more than you say here, and you can stop it any time (Ctrl-C: it finishes cleanly).\n\n");
  const unsigned hw = std::max(1u, std::thread::hardware_concurrency()); const size_t ram = mem_total_bytes(); const std::string home = auth::home_dir(); std::error_code ec; std::filesystem::create_directories(home + "/.synczero", ec);
  const std::error_code ec0 = ec; const auto spc = std::filesystem::space(home + "/.synczero", ec); const size_t freeb = ec ? 0 : (size_t)spc.available; (void)ec0;
  printf("This computer has %u CPU threads, %s of memory and %s free on the disk that holds your home directory.\n\n", hw, hs((double)ram).c_str(), hs((double)freeb).c_str());
  std::vector<std::string> a = {"node"};
  const std::string dir = ask("Where may the node keep its data (the model's pieces)?", home + "/.synczero/worker"); a.push_back("--dir"); a.push_back(dir);
  std::string disk; do disk = ask("How much DISK space may it use for its part of the model?", "8G"); while (!size_ok(disk, "disk"));
  if (parse_size(disk) > freeb && freeb > 0) printf("  note: that is more than the %s that is free now\n", hs((double)freeb).c_str());
  std::string mem; do mem = ask("How much MEMORY (RAM) may it use?", ram >= (4ull << 30) ? "1G" : "512M"); while (!size_ok(mem, "memory"));
  if (ram > 0 && parse_size(mem) > ram) printf("  note: that is more than this computer's %s\n", hs((double)ram).c_str());
  std::string thr; for (;;) { thr = ask("How many CPU THREADS may it use? (this computer has " + std::to_string(hw) + ")", std::to_string(std::min(2u, hw))); if (atoi(thr.c_str()) >= 1) break; printf("  a number of threads, at least 1\n"); }
  a.push_back("--disk"); a.push_back(disk); a.push_back("--ram"); a.push_back(mem); a.push_back("--threads"); a.push_back(std::to_string(atoi(thr.c_str())));
  if (parse_size(disk) > 8000000000ull || parse_size(mem) > 1000000000ull) a.push_back("--force-quota");   // (asked for and given: more than the test-phase defaults)
  if (yes("Does this computer run around the clock (the swarm then keeps a copy of the whole model on it while it is small)?", false)) a.push_back("--always-on");
  if (!yes("May this node take the coordinator role when the swarm needs one (it must then be reachable and mostly on)?", true)) a.push_back("--no-master");
  printf("\nLooking for a swarm on this network (a few seconds)...\n"); fflush(stdout);
  const auto found = beacon::discover(4.0, false);
  if (found.size() > 1) { printf("More than one swarm announces itself on this network: there must be only one. Stop the others, or give the address of the one to join.\n"); }
  if (found.size() == 1) {
    printf("Found the swarm (%.8s), its leader is at %s:%d.\n", found[0].swarm_id.c_str(), found[0].ctl_host.c_str(), found[0].ctl_port);
    if (!yes("Join it?", true)) { printf("Then give the address of the swarm to join (HOST:PORT of its leader), or leave it empty to cancel.\n"); const std::string ad = ask("Address", ""); if (ad.empty()) return {}; a.push_back("--master"); a.push_back(ad); }
  } else {
    printf("%s\n", found.empty() ? "No swarm announces itself on this network." : "");
    const std::string what = ask("[a] give the ADDRESS of the swarm to join, [w] just wait for it to appear on the network (there is only ONE swarm)", "a");
    if (what[0] == 'a' || what[0] == 'A') {
      printf("A swarm on the INTERNET is joined through one of its nodes that everybody can reach (its owner gives you HOST:PORT; this computer needs no open port: it takes part through that node).\nA swarm on a network you can reach directly is joined with the address of its leader.\n");
      const std::string ad = ask("Address of the swarm (HOST:PORT)", ""); if (ad.empty()) return {};
      const bool inet = yes("Is that the address of a node on the internet (others reach this computer only through it)?", true);
      a.push_back(inet ? "--join" : "--master"); a.push_back(ad); }
  }
  printf("\nThis is what will be started (you can run exactly this line yourself any time):\n\n    %s\n\n", line_of(a).c_str());
  if (!write_conf(a)) printf("(could not save the settings in %s)\n", conf_path().c_str()); else printf("The settings are saved: next time `synczero` alone starts this node without asking; `synczero setup` asks again.\n");
  if (!yes("Start the node now?", true)) { printf("Not started. Start it later with: synczero\n"); return {}; }
  return a;
}

// synczero join [synczero://HOST:PORT/KEY | HOST:PORT] [--threads N] [--ram SIZE] [--disk SIZE] [--dir DIR]: add THIS computer to a swarm without questions. What it may use comes from the computer: half of its CPU threads, half
// of its memory, half of the free disk - it never uses more, and a flag overrides any of them. Without an address it looks for the swarm on this network (the beacon); an address on a private network is a
// leader to join directly, any other address (or a link) is a node on the internet to join through. The settings are saved: next time `synczero` alone starts this node.
static std::vector<std::string> quick_join(const std::string& target_in, bool helper) {
  std::string target = target_in;
  const unsigned hw = std::max(1u, std::thread::hardware_concurrency()); const size_t ram = mem_total_bytes(); const std::string home = auth::home_dir(); std::error_code ec; std::filesystem::create_directories(home + "/.synczero", ec);
  const auto spc = std::filesystem::space(home + "/.synczero", ec); const size_t freeb = ec ? 0 : (size_t)spc.available;
  auto mb = [](size_t b) { return std::to_string(std::max<size_t>(1, b / 1000000)) + "M"; };
  const std::string dir = opt("--dir", home + (helper ? "/.synczero/helper" : "/.synczero/worker")); const int thr = std::max(1, (int)optd("--threads", (double)std::max(1u, hw / 2)));
  const std::string ramS = opt("--ram", mb(ram ? std::max<size_t>(512000000ull, ram / 2) : 1000000000ull)), diskS = opt("--disk", mb(freeb ? std::max<size_t>(1000000000ull, freeb / 2) : 8000000000ull));
  if (parse_size(ramS) == 0 || parse_size(diskS) == 0) { fprintf(stderr, "--ram and --disk are sizes like 4G, 500M or 2T\n"); return {}; }
  std::vector<std::string> a = {"node", "--dir", dir, "--disk", diskS, "--ram", ramS, "--threads", std::to_string(thr)};
  if (parse_size(diskS) > 8000000000ull || parse_size(ramS) > 1000000000ull) a.push_back("--force-quota");
  if (!has_flag("--can-lead")) a.push_back("--no-master");   // a computer that joins like this may be switched off at any time: it must not become the leader (--can-lead lets it)
  std::string where;
  if (target.empty()) {
    printf("Looking for a swarm on this network (a few seconds)...\n"); fflush(stdout);
    const auto found = beacon::discover(4.0, false);
    if (found.size() > 1) { fprintf(stderr, "More than one swarm announces itself on this network: there must be only one. Give the address of the one to join: synczero join HOST:PORT\n"); return {}; }
    if (found.empty()) { fprintf(stderr, "No swarm announces itself on this network. Give its address or link: synczero join HOST:PORT   or   synczero join synczero://HOST:PORT/KEY\n"); return {}; }
    where = found[0].ctl_host + ":" + std::to_string(found[0].ctl_port); a.push_back("--master"); a.push_back(where);
  } else if (target.rfind("synczero://", 0) == 0) { where = target; a.push_back("--join"); a.push_back(target); }
  else { size_t c = target.rfind(':');
    if (c == std::string::npos) {   // just a host (10.0.0.200): the leader's API port is the usual one, and it says where the control port is
      try { const Json st = Json::parse(http_call(target + ":7080", "GET", "/status")); const int cp = (int)st.get("master").get("control_port").num(0); if (cp > 0) target += ":" + std::to_string(cp); } catch (std::exception&) {}
      c = target.rfind(':'); if (c == std::string::npos) { fprintf(stderr, "no swarm answers at %s:7080: give HOST:PORT (or a synczero:// link)\n", target.c_str()); return {}; } } where = target; const std::string host = target.substr(0, c); const int port = atoi(target.c_str() + c + 1);
    if (!net::private_address(host)) { a.push_back("--join"); a.push_back(target); }   // a node on the internet: take part through it
    else { const net::Reply r = net::rpc(host, port, "WHO", nullptr, 2000, 3000);   // on a network we reach directly: a NODE's port answers WHO (then ask it who leads), anything else is taken for the leader's control port
      if (r.ok) { a.push_back("--join"); a.push_back(target); a.push_back("--direct"); }
      else {   // the leader: --master wants its CONTROL port, but the address the dashboard shows is its API port - which tells the control port when asked
        std::string ctl = target; try { const Json st = Json::parse(http_call(target, "GET", "/status")); const int cp = (int)st.get("master").get("control_port").num(0); if (cp > 0) { ctl = host + ":" + std::to_string(cp); if (ctl != target) printf("(%s is the leader's API port; its control port is %d)\n", target.c_str(), cp); } } catch (std::exception&) {}
        a.push_back("--master"); a.push_back(ctl); where = ctl; } } }
  if (helper) { printf("\nHelping the swarm at %s until you press Ctrl-C (or close this window).\nIt may use %d of %u CPU threads, %s of memory and %s of disk - never more (change it with --threads, --ram, --disk). It does not lead, asks nothing and saves no settings.\nThe swarm uses this computer for training as soon as it holds a copy of the model (the owner's swarm must keep replication 2 or more, and train with --dp auto).\n\n", where.c_str(), thr, hw, ramS.c_str(), diskS.c_str()); return a; }
  printf("\nAdding this computer to the swarm at %s.\nIt may use %d of %u CPU threads, %s of memory and %s of disk (it never uses more; change it with --threads, --ram, --disk). It will not take the leader role, so you can switch it off whenever you like (Ctrl-C ends it cleanly; closing the window or pulling the plug is tolerated too).\nRunning exactly this line - and saved, so that `synczero` alone starts this node next time:\n\n    %s\n\n", where.c_str(), thr, hw, ramS.c_str(), diskS.c_str(), line_of(a).c_str());
  if (!write_conf(a)) printf("(could not save the settings in %s)\n", conf_path().c_str());
  return a;
}

// A build that does not pass the arithmetic self-test (src/numerics.hpp) would make a swarm's results differ in the last bits: it does not take part.
static bool require_verified_numerics() {
  if (numerics_verified()) return true;
  fprintf(stderr, "This build of synczero does not compute the reference arithmetic (its self-test hash is %s, the reference's %016llx), so it would make a swarm's results differ in the last bits. It refuses to take part.\n"
          "Likely causes: a compiler flag that changes floating-point results (-ffast-math, -ffp-contract=fast), or a CPU or OS whose floating point is not IEEE-754.\n"
          "Build it with this repository's CMakeLists.txt, or use a release. (synczero version says more.)\n", numerics_class().substr(numerics_class().find('!') + 1).c_str(), (unsigned long long)kNumericsFingerprint);
  return false;
}

// ---- a plain start with nothing set up: no questions (docs/ZERO-CONFIG.md) ----------------------------------------------------------------------------------------------------------------------
// The notice a computer gets before it lends itself (shown once; accepted with Enter in a terminal, or by --yes / SYNCZERO_YES=1 where there is none).
static bool consent_given(bool tty) {
  const std::string cf = seeds::dir() + "/consent"; if (std::filesystem::exists(cf) || has_flag("--yes") || getenv("SYNCZERO_YES")) { if (!std::filesystem::exists(cf)) { std::error_code ec; std::filesystem::create_directories(seeds::dir(), ec); std::ofstream(cf) << "accepted\n"; } return true; }
  printf("\nsynczero - a language model that lives on many computers\n\n"
         "Starting this lends part of this computer to a shared model. It will use at most half of this computer's CPU threads, half of its memory and half of its free disk, only while the program runs;\n"
         "it keeps pieces of the model under %s, and sends and receives them over the network (other computers in the swarm see this computer's address). Nothing is started at login.\n"
         "Stop it any time with Ctrl-C (or close the window); remove everything by deleting %s.\n\n", seeds::dir().c_str(), seeds::dir().c_str()); fflush(stdout);
  if (!tty) { fprintf(stderr, "Not started: there is no terminal to ask in. Start it once in a terminal, or add --yes (or set SYNCZERO_YES=1) to say that this is fine.\n"); return false; }
  printf("Press Enter to start (or Ctrl-C to cancel): "); fflush(stdout); std::string l; if (!std::getline(std::cin, l)) return false;
  std::error_code ec; std::filesystem::create_directories(seeds::dir(), ec); std::ofstream(cf) << "accepted\n"; return true;
}
// Look for the swarm until one answers: the local network, then the seeds (the owner's, the built-in ones, the peers remembered last time). Never creates a swarm. Returns the arguments of the node to start.
static std::vector<std::string> auto_launch(bool tty) {
  if (!consent_given(tty)) return {};
  printf("synczero: looking for the swarm (local network, then the seeds). Ctrl-C stops.\n"); fflush(stdout);
  for (int round = 0, wait = 5;; round++) {
    { const auto seen = beacon::discover(3.0, false); if (seen.size() == 1) { const std::string t = seen[0].ctl_host + ":" + std::to_string(seen[0].ctl_port); printf("Found the swarm on the local network at %s.\n", t.c_str()); auto a = quick_join(t, false); if (!a.empty()) return a; } }
    for (auto& cand : seeds::candidates()) {
      std::string host; int port = 0; if (!seeds::host_port(cand, host, port)) continue;
      const int fd = net::dial_tcp(host, port, 1500); if (fd < 0) continue; sock::close(fd);   // (quick and polite: only an address that answers is tried for real)
      printf("A seed answers: %s\n", cand.c_str()); fflush(stdout); auto a = quick_join(cand, false); if (!a.empty()) return a;
    }
    printf("%s: no swarm reachable yet (not on this network, no seed answers). Trying again in %d s.%s\n", round == 0 ? "synczero" : "synczero", wait, round == 0 ? " The seeds: synczero seeds" : ""); fflush(stdout);
    std::this_thread::sleep_for(std::chrono::seconds(wait)); wait = std::min(60, wait * 2);
  }
}
// synczero seeds [add TARGET | remove TARGET]: where this computer looks for the swarm.
static int cmd_seeds() {
  if (A.size() >= 3 && A[1] == "add") { printf(seeds::add_user_seed(A[2]) ? "added %s to %s\n" : "%s is already in %s\n", A[2].c_str(), seeds::user_file().c_str()); return 0; }
  if (A.size() >= 3 && A[1] == "remove") { printf(seeds::remove_user_seed(A[2]) ? "removed %s\n" : "%s is not in %s\n", A[2].c_str(), seeds::user_file().c_str()); return 0; }
  printf("Where this computer looks for the swarm, in this order (after the local network):\n"); int n = 0; for (auto& s : seeds::candidates()) printf("  %d. %s\n", ++n, s.c_str());
  printf("Add one: synczero seeds add HOST | HOST:PORT | synczero://HOST:PORT/KEY   (file: %s)\n", seeds::user_file().c_str()); return 0;
}
// ---- synczero seed: the first node of a swarm sets itself up (docs/ZERO-CONFIG.md, "The seed") --------------------------------------------------------------------------------------------------
// A python with pyarrow (what scripts/hf_fetch.py and corpus_feed.py need to read the parquet files of Hugging Face): the one on the path if it has it, else a virtual environment of our own (~/.synczero/venv) with pyarrow in it.
static std::string seed_python(const std::string& log) {
  namespace fs = std::filesystem; const std::string marker = seeds::dir() + "/python"; std::error_code ec;
  auto works = [&](const std::string& py) { return !py.empty() && seedup::run_logged(py, {"-c", "import pyarrow, sys; sys.exit(0 if sys.version_info >= (3, 6) else 1)"}, log) == 0; };
  { std::ifstream f(marker); std::string py; if (f && std::getline(f, py) && works(py)) return py; }
  auto remember = [&](const std::string& py) { fs::create_directories(seeds::dir(), ec); std::ofstream(marker) << py << "\n"; return py; };
  std::vector<std::string> pys; for (const char* n : {"python3", "python"}) { const std::string p = seedup::path_find(n); if (!p.empty()) pys.push_back(p); }
  for (auto& p : pys) if (works(p)) return remember(p);
  const std::string venv = seeds::dir() + "/venv";
#ifdef _WIN32
  const std::string vpy = venv + "/Scripts/python.exe";
#else
  const std::string vpy = venv + "/bin/python";
#endif
  for (auto& p : pys) {
    printf("  python has no pyarrow: making a virtual environment in %s and installing it (needs the internet, a minute or two)\n", venv.c_str()); fflush(stdout);
    fs::remove_all(venv, ec); if (seedup::run_logged(p, {"-m", "venv", venv}, log) == 0 && seedup::run_logged(vpy, {"-m", "pip", "install", "--quiet", "pyarrow"}, log) == 0 && works(vpy)) return remember(vpy);
    if (seedup::run_logged(p, {"-m", "pip", "install", "--user", "--quiet", "pyarrow"}, log) == 0 && works(p)) return remember(p);
    if (seedup::run_logged(p, {"-m", "pip", "install", "--user", "--quiet", "--break-system-packages", "pyarrow"}, log) == 0 && works(p)) return remember(p);
  }
  return "";
}
static std::vector<std::string> seed_launch() {
  namespace fs = std::filesystem; const bool tty = os::is_tty(0); const std::string home = auth::home_dir(), dir = opt("--dir", home + "/.synczero/seed"), work = home + "/.synczero/seedwork", log = home + "/.synczero/seed-setup.log"; std::error_code ec;
  fs::create_directories(home + "/.synczero", ec);
  printf("\nsynczero seed - the owner's computer, the seed of the swarm\n\nThis computer is the SEED: it holds the whole model, trains it, is the address the others join, and feeds the swarm with text from Hugging Face (Wikipedia, FineWeb-Edu, Cosmopedia: licenses CC BY-SA / GFDL, ODC-By, Apache-2.0) as there is room.\n"
         "It will use at most half of its CPU threads, half of its memory and half of its free disk. The owner's key (who may train and administer the swarm) is %s/owner.key: keep a copy. Nothing is started at login.\n\n", dir.c_str()); fflush(stdout);
  if (!has_flag("--yes") && !getenv("SYNCZERO_YES")) {
    if (!tty) { fprintf(stderr, "Not started: there is no terminal to ask in. Add --yes (or set SYNCZERO_YES=1) to say that this is fine.\n"); return {}; }
    printf("Press Enter to set it up (or Ctrl-C to cancel): "); fflush(stdout); std::string l; if (!std::getline(std::cin, l)) return {};
  }
  {   // THERE IS ONE SWARM (the owner's Raspberry Pi leads it): a seed that already holds it is ADOPTED - the automatic parts (fixed ports, the public address, the corpus feed) are added to its saved settings, nothing is created.
    std::vector<std::string> saved; std::string when; const bool have_conf = read_conf(saved, when); std::string sdir = opt("--dir", ""); if (sdir.empty() && have_conf) for (size_t i = 0; i + 1 < saved.size(); i++) if (saved[i] == "--dir") sdir = saved[i + 1];
    if (sdir.empty()) sdir = dir; const bool has_swarm = fs::exists(sdir + "/swarm.id") || fs::exists(sdir + "/master-state/master.txt");
    if (has_swarm) {
      std::vector<std::string> a2; bool conf_is_this = false; if (have_conf) for (size_t i = 0; i + 1 < saved.size(); i++) if (saved[i] == "--dir" && fs::path(saved[i + 1]).lexically_normal() == fs::path(sdir).lexically_normal()) conf_is_this = true;
      if (conf_is_this) a2 = saved; else { const unsigned hw2 = std::max(1u, std::thread::hardware_concurrency()); const size_t ram2 = mem_total_bytes(); std::error_code e2; const auto sp2 = fs::space(sdir, e2); seedup::Budget b2 = seedup::budget_for(hw2, ram2, e2 ? 0 : (size_t)sp2.available);
        a2 = {"node", "--always-on", "--force-quota", "--dir", sdir, "--threads", opt("--threads", std::to_string(b2.threads)), "--ram", opt("--ram", std::to_string(b2.ram)), "--disk", opt("--disk", std::to_string(b2.disk))}; }
      auto has = [&](const char* f) { return std::find(a2.begin(), a2.end(), f) != a2.end(); }; auto add2 = [&](const char* f, const std::string& v) { if (!has(f)) { a2.push_back(f); if (!v.empty()) a2.push_back(v); } };
      a2.erase(std::remove(a2.begin(), a2.end(), std::string("--new")), a2.end());   // (this swarm exists: no restart of this computer may ever create another)
      add2("--port", opt("--port", "7100")); add2("--control-port", opt("--control-port", "7000")); add2("--http-port", opt("--http-port", "7080"));
      std::string adv = opt("--advertise", ""); if (adv.empty()) adv = seedup::known_public_address(); if (!adv.empty()) add2("--advertise", adv);
      if (!has("--feed")) { printf("Python with pyarrow, for the corpus feed ...\n"); fflush(stdout); const std::string py = seed_python(log); if (!py.empty()) { a2.push_back("--feed"); add2("--feed-piece", opt("--feed-piece", "64M")); add2("--feed-python", py); } else printf("(no python with pyarrow: the corpus feed is left off; see %s)\n", log.c_str()); }
      printf("This computer holds the swarm (%s): it is adopted, nothing is created. It will run with the fixed ports, its public address and the corpus feed:\n\n    %s\n\n", sdir.c_str(), line_of(a2).c_str());
      if (!write_conf(a2)) printf("(could not save the settings in %s)\n", conf_path().c_str()); return a2;
    }
    if (!has_flag("--new")) { fprintf(stderr, "There is no swarm in %s. There is only ONE swarm, and it exists already: this computer joins it with a plain `synczero` (or `synczero join`). A new swarm is only ever started on purpose, as a recovery: docs/RECOVERY.md.\n", sdir.c_str()); return {}; }
  }
  { printf("Looking for a swarm on this network first (a few seconds): there is only one swarm, and a seed never starts a second ...\n"); fflush(stdout); const auto seen = beacon::discover(3.5, false);
    std::string mine; { std::ifstream f(dir + "/swarm.id"); f >> mine; }
    for (auto& i : seen) if (mine.empty() || i.swarm_id != mine) { fprintf(stderr, "A swarm already announces itself on this network (%.8s, its leader is at %s:%d). There is only ONE swarm: this computer joins it (plain `synczero`, or `synczero join %s:%d`) instead of creating another.\n"
                                                                                  "If that swarm is yours and this computer is meant to be its seed, start the saved settings with a plain `synczero`.\n", i.swarm_id.c_str(), i.ctl_host.c_str(), i.ctl_port, i.ctl_host.c_str(), i.ctl_port); return {}; } }
  const unsigned hw = std::max(1u, std::thread::hardware_concurrency()); const size_t ram = mem_total_bytes(); const auto spc = fs::space(home + "/.synczero", ec); const size_t freeb = ec ? 0 : (size_t)spc.available;
  seedup::Budget b = seedup::budget_for(hw, ram, freeb); if (opt("--threads", "") != "") b.threads = std::max(1, atoi(opt("--threads", "").c_str())); if (opt("--ram", "") != "" && parse_size(opt("--ram", "")) > 0) b.ram = parse_size(opt("--ram", "")); if (opt("--disk", "") != "" && parse_size(opt("--disk", "")) > 0) b.disk = parse_size(opt("--disk", ""));
  seedup::Shape sh = seedup::shape_for(b.ram); size_t tokbytes = sh.tokenizer_bytes; int vocab = sh.vocab; if (const char* e = getenv("SYNCZERO_SEED_TOKBYTES")) tokbytes = (size_t)atoll(e); if (const char* e = getenv("SYNCZERO_SEED_VOCAB")) vocab = atoi(e);   // (the last two: tests)
  printf("This computer: %u CPU threads, %s of memory, %s free disk. The seed may use %d threads, %s of memory, %s of disk -> a %s model (d %d, %d layers, vocabulary %d); it grows by itself later.\n\n", hw, hs((double)ram).c_str(), hs((double)freeb).c_str(), b.threads, hs((double)b.ram).c_str(), hs((double)b.disk).c_str(), sh.tier, sh.d, sh.layers, vocab); fflush(stdout);
  const std::string tokfile = dir + "/general.bpe"; fs::create_directories(dir, ec);
  if (!fs::exists(tokfile)) {
    printf("1/3 Python with pyarrow (to read the datasets) ...\n"); fflush(stdout); const std::string py = seed_python(log);
    if (py.empty()) { fprintf(stderr, "Could not find or install python 3.6+ with pyarrow (see %s). Install python3 and run: python3 -m venv ~/venv && ~/venv/bin/pip install pyarrow   then start `synczero seed` again.\n", log.c_str()); return {}; }
    printf("    using %s\n2/3 Text for the tokenizer (%s in all) ...\n", py.c_str(), hs((double)tokbytes).c_str()); fflush(stdout);
    fs::remove_all(work, ec); fs::create_directories(work, ec); const std::string hf = seedup::find_script("hf_fetch.py"), mix = seedup::find_script("mix_text.py");
    if (hf.empty() || mix.empty()) { fprintf(stderr, "scripts/hf_fetch.py and scripts/mix_text.py are not next to the program (a release has them in scripts/).\n"); return {}; }
    std::vector<std::string> mixargs = {mix, "--out", work + "/mix.txt"}; int got = 0;
    for (auto& src : seedup::sources()) {
      const size_t nb = std::max<size_t>(1 << 20, tokbytes * (size_t)src.share / 100); const std::string out = work + "/" + src.name;
      printf("    %s: %s ...", src.name, hs((double)nb).c_str()); fflush(stdout);
      if (seedup::run_logged(py, {hf, src.tok_dataset, "--file", src.tok_file, "--max-bytes", std::to_string(nb), "--out", out}, log) == 0) { printf(" ok\n"); mixargs.push_back(out + ":" + std::to_string(nb)); got++; } else printf(" failed (see %s)\n", log.c_str()); fflush(stdout);
    }
    if (got < 2) { fprintf(stderr, "Fetched text from fewer than two sources: the tokenizer would be poor and cannot be changed later. Check the internet connection and %s, then start `synczero seed` again.\n", log.c_str()); return {}; }
    if (seedup::run_logged(py, mixargs, log) != 0) { fprintf(stderr, "mixing the text failed (see %s)\n", log.c_str()); return {}; }
    printf("3/3 Learning the tokenizer (%d symbols) ...\n", vocab); fflush(stdout);
    if (seedup::run_logged(os::exe_path(), {"tokenizer", "train", work + "/mix.txt", "--vocab", std::to_string(vocab), "--out", tokfile + ".tmp"}, log) != 0) { fprintf(stderr, "learning the tokenizer failed (see %s)\n", log.c_str()); return {}; }
    fs::rename(tokfile + ".tmp", tokfile, ec); fs::remove_all(work, ec);
  } else printf("The tokenizer is there already (%s).\n", tokfile.c_str());
  std::vector<std::string> a = {"node", "--new", "--always-on", "--force-quota", "--dir", dir, "--threads", std::to_string(b.threads), "--ram", std::to_string(b.ram), "--disk", std::to_string(b.disk),
    "--arch", "llama", "--d", std::to_string(sh.d), "--layers", std::to_string(sh.layers), "--heads", std::to_string(sh.heads), "--kv-heads", std::to_string(sh.kv_heads), "--ctx", std::to_string(sh.ctx), "--tokenizer", tokfile, "--replication", "2",
    "--port", opt("--port", "7100"), "--control-port", opt("--control-port", "7000"), "--http-port", opt("--http-port", "7080"), "--feed", "--feed-piece", sh.piece};
  std::string adv = opt("--advertise", ""); if (adv.empty()) adv = seedup::known_public_address(); if (!adv.empty()) { a.push_back("--advertise"); a.push_back(adv); printf("It tells the others its address: %s\n", adv.c_str()); }
  { const std::string py = [&] { std::ifstream f(seeds::dir() + "/python"); std::string x; std::getline(f, x); return x; }(); if (!py.empty()) { a.push_back("--feed-python"); a.push_back(py); } }
  printf("\nThis is what will be started (and what a plain `synczero` starts next time):\n\n    %s\n\n", line_of(a).c_str()); if (!write_conf(a)) printf("(could not save the settings in %s)\n", conf_path().c_str());
  return a;
}
int main(int argc, char** argv) {
  update::remember_args(argc, argv);   // (a node that updates itself starts the same command again)
  fm::set_default_fp_state();   // round to nearest, no flush-to-zero: what the arithmetic of the swarm assumes (src/fmath.hpp)
  for (int i = 1; i < argc; i++) A.push_back(argv[i]);
  if (!A.empty() && (A[0] == "join" || A[0] == "helper")) {   // synczero join [ADDRESS]: this computer becomes a node of the swarm, no questions; synczero helper [ADDRESS]: the same for a while, saving nothing
    std::string t; for (size_t i = 1; i < A.size(); i++) { if (A[i].rfind("--", 0) == 0) { if (A[i] == "--threads" || A[i] == "--ram" || A[i] == "--disk" || A[i] == "--dir") i++; } else if (t.empty()) t = A[i]; }
    const bool helper_mode = A[0] == "helper"; A = quick_join(t, helper_mode); if (A.empty()) return 1;
  }
  if (!A.empty() && A[0] == "seed") { A = seed_launch(); if (A.empty()) return 1; }   // the first node of a swarm: shape, tokenizer, text - all chosen and fetched by itself
  if (A.empty() || A[0] == "setup" || A[0].rfind("--", 0) == 0) {   // no command (flags such as --yes, --threads may be there): this is a node - start the one set up before, or find the swarm
    const bool again = !A.empty() && A[0] == "setup"; std::vector<std::string> saved; std::string when;
    if (!again && read_conf(saved, when)) { printf("Starting your node with the settings you chose%s%s (change them: synczero setup):\n    %s\n\n", when.empty() ? "" : " on ", when.c_str(), line_of(saved).c_str()); A = saved; }
    else if (!again) { A = auto_launch(os::is_tty(0)); if (A.empty()) return 1; }   // (nothing set up here: no questions - docs/ZERO-CONFIG.md; `synczero setup` asks them)
    else if (false) { fprintf(stderr, "synczero takes part in a swarm of computers that together hold a language model.\nRun it in a terminal without arguments and it asks how much of this machine it may use (disk, memory, CPU threads), or give the command yourself: synczero node --disk 8G --ram 1G --threads 2 (README.md, \"Getting started\").\n"); return 2; }
    else { try { A = interactive_setup(std::cin, os::is_tty(0)); } catch (std::exception& e) { fprintf(stderr, "%s\n", e.what()); return 1; } if (A.empty()) return 0; }
  }
  if (!A.empty() && A[0] == "seeds") return cmd_seeds();
  if (A.size() >= 2 && A[0] == "service") return service_cmd(A[1]);
  if (A.size() == 1 && A[0] == "service") return service_cmd("");
  if (has_flag("--punch")) os::set_env("SYNCZERO_PUNCH", "1");   // hole punching (direct connections between nodes behind routers, with the relay as go-between): off unless asked for - README, "The router"
  if (!A.empty() && A[0] == "node") A[0] = "worker";   // a node is a worker: the same program, the same command
  auth::trainer_key_override() = opt("--trainer-key", "");   // the node key of a node the owner allowed to train (the swarm runs its trainer with it)
  auth::owner_key_override() = opt("--owner-key", "");   // the owner's private key, for commands that change the swarm (default: $SYNCZERO_OWNER_KEY, ~/.synczero/owner.key, ~/.synczero/worker/owner.key)
  if (A.size() < 2 && !(A.size() == 1 && (A[0] == "leader" || A[0] == "version" || A[0] == "grow" || A[0] == "chat" || A[0] == "ask" || A[0] == "owner"))) { puts("usage: synczero init|status|train|sample|serve <cluster_dir> [options]\n"
      "  cluster-init --dir D --layers 8 --d 128 --replication 2 | master --dir D --port 7000 --http 7080\n  data add PATH... [--chunk 4M] [--source FILE | --source-name N --source-license L] | data list | data sources | data cat [FILE] | data clear   (the corpus that lives in the swarm; dtrain without --data trains on it)\n  tokenizer train PATH... --vocab 8192 --out FILE | tokenizer stats FILE PATH... | tokenizer encode FILE TEXT | tokenizer decode FILE ID...   (a byte-pair-encoding tokenizer learned from text)\n  worker [--master HOST[:PORT]] --disk 8G --ram 1G --threads 2   (finds the swarm on the LAN by itself without --master; identity, data dir, port, address: automatic; optional --dir D --port P --name LABEL --advertise ADDR --nice 10 --ram-policy scan|lru --prefetch --kv-max 0.5) | ctl HOST:HTTP status|watch|health|replication N\n  push   <local_dir> --master HOST:HTTP   (upload a trained local model into the cluster)\n  pull   <local_dir> --master HOST:HTTP   (export the cluster's weights into a local model dir)\n  dtrain --master HOST:HTTP --data file.txt --steps N --batch 8 --lr 3e-3 [--seed 42 --log-every 1 --retries 6 --microbatches M --dp G --snapshot-every 100 --reattach 300 --lr-schedule cosine|constant --rescan 60 --grow --grow-max-layers N --grow-every 500 --grow-free 0.35 --no-ram --no-chain]   (--steps 0: a standing run with no end, stopped by SIGINT/SIGTERM; --data may be a directory)   (distributed training)\n  (single-process mode:)\n  init   <dir> --nodes N --d 64 --layers 4 --heads 4 --ctx 64 --ff 256 --seed 1\n  train  <dir> --data file.txt --steps 500 --batch 8 --lr 3e-3 [--seed 42 --log-every 25 --threads N]\n  grow   <src_dir> <new_dir> --add-layers N [--at POS] --ff NEW [--ckpt DIR --out-ckpt DIR]   (same function, more capacity)\n  status <dir>   |   sum <dir> (fingerprint of the weights)\n"
      "  sample <dir> --prompt TEXT --n 200 --temp 0.8 [--seed S]\n  serve  <dir> --port 8080 --host 127.0.0.1"); return 1; }
  try {
    if (A[0] == "crypto" && A.size() >= 3) {   // developer tool, used by tests/crypto_demo.sh to cross-check src/crypto.hpp against Python: crypto pub SEEDHEX | sign SEEDHEX FILE | verify PKHEX SIGHEX FILE | sha512 FILE
      auto slurp = [](const std::string& f) { std::ifstream in(f, std::ios::binary); return std::string((std::istreambuf_iterator<char>(in)), {}); };
      uint8_t seed[32], pk[32], sg[64];
      if (A[1] == "sha512") { printf("%s\n", crypto::sha512_hex(slurp(A[2])).c_str()); return 0; }
      if (A[1] == "pub" || A[1] == "sign") { if (!crypto::unhex(A[2], seed, 32)) return 2; crypto::ed25519_pubkey(seed, pk); if (A[1] == "pub") { printf("%s\n", crypto::hex(pk, 32).c_str()); return 0; }
        const std::string m = slurp(A.size() > 3 ? A[3] : ""); crypto::ed25519_sign(seed, pk, (const uint8_t*)m.data(), m.size(), sg); printf("%s\n", crypto::hex(sg, 64).c_str()); return 0; }
      if (A[1] == "verify" && A.size() > 4) { const std::string m = slurp(A[4]); printf("%d\n", crypto::verify_hex(A[2], m, A[3]) ? 1 : 0); return 0; }
      return 2;
    }
    if (A[0] == "owner") {   // synczero owner show | init [--out FILE]
      if (A.size() > 1 && A[1] == "init") { const std::string out = opt("--out", auth::home_dir() + "/.synczero/owner.key"); std::filesystem::create_directories(std::filesystem::path(out).parent_path()); const std::string pk = make_owner_key(out); printf("public key: %s\n", pk.c_str()); return 0; }
      const std::string f = auth::find_owner_key(); crypto::KeyPair k; if (f.empty() || !auth::load_key(f, k)) { fprintf(stderr, "no owner key found (looked at --owner-key, $SYNCZERO_OWNER_KEY, ~/.synczero/owner.key, ~/.synczero/worker/owner.key)\n"); return 1; }
      printf("owner key: %s\npublic key: %s\n", f.c_str(), k.pk_hex().c_str()); return 0;
    }
    if (A[0] == "token") {   // synczero token [--days 30] [--dir NODE_DIR]: a bearer token for THIS node (use it as ANTHROPIC_AUTH_TOKEN / --token): requests carrying it are charged to this node's budget
      const std::string dir = opt("--dir", auth::home_dir() + "/.synczero/worker"); crypto::KeyPair k; std::string id; { std::ifstream f(dir + "/worker.id"); f >> id; }
      if (!auth::load_key(dir + "/node.key", k) || id.empty()) { fprintf(stderr, "no node here: %s has no worker.id / node.key (start a node first, or give --dir)\n", dir.c_str()); return 1; }
      printf("%s\n", auth::make_node_token(k, id, (long)(optd("--days", 30) * 86400)).c_str()); return 0;
    }
    if (A[0] == "ask" || A[0] == "complete") return cmd_ask();
    if (A[0] == "probe") return cmd_probe();
    if (A[0] == "chat") return cmd_chat();
    if (A[0] == "cluster-init") {
      Config c; c.d = (int)optd("--d", 64); c.layers = (int)optd("--layers", 4); c.heads = (int)optd("--heads", 4); c.ctx = (int)optd("--ctx", 64); c.ff = (int)optd("--ff", 4 * c.d); apply_arch(c);
      std::string owner_pk; std::filesystem::create_directories(opt("--dir", ""));
      if (!has_flag("--no-owner")) owner_pk = make_owner_key(opt("--owner-key-out", opt("--dir", "") + "/owner.key"));
      const std::string tokt = tokenizer_option(c);
      Master::create(opt("--dir", ""), c, (int)optd("--replication", 2), (uint64_t)optd("--seed", 1), owner_pk, tokt);
      printf("master state created in %s: %zu params, %zu shards, R=%d%s\n", opt("--dir", "").c_str(), count_params(c), shard_names(c).size(), (int)optd("--replication", 2), owner_pk.empty() ? " (no owner key: anyone who can reach the swarm may train, push and administer it)" : ""); return 0;
    }
    if (A[0] == "grow") return cmd_grow(A.size() > 1 ? A[1] : "", A.size() > 2 ? A[2] : "");
    if (A[0] == "release") {   // synczero release push PACKAGE.tar.gz: the owner puts a release into the swarm; its nodes install it by themselves, one at a time (src/update.hpp)
      if (A.size() < 3 || A[1] != "push") { fprintf(stderr, "usage: synczero release push synczero-VERSION-PLATFORM.(tar.gz|zip) [--version V] [--platform P] [--numerics CLASS] [--master HOST:PORT]\nneeds the owner key; the nodes check the signature with it, so nothing else vouches for the release\n"); return 2; }
      std::ifstream in(A[2], std::ios::binary); if (!in) { fprintf(stderr, "cannot read %s\n", A[2].c_str()); return 1; } const std::string pkg((std::istreambuf_iterator<char>(in)), {});
      std::string ver = opt("--version", ""), plat = opt("--platform", ""), numc = opt("--numerics", ""); std::string base = std::filesystem::path(A[2]).filename().string();
      if ((ver.empty() || plat.empty()) && base.rfind("synczero-", 0) == 0) { std::string rest = base.substr(9); size_t e = rest.find(".tar.gz"); if (e == std::string::npos) e = rest.find(".zip"); if (e != std::string::npos) rest.resize(e); size_t d = rest.find("-linux-"); if (d == std::string::npos) d = rest.find("-windows-"); if (d != std::string::npos) { if (ver.empty()) ver = rest.substr(0, d); if (plat.empty()) plat = rest.substr(d + 1); } }
      if (ver.empty() || plat.empty()) { fprintf(stderr, "which release is this? name the file synczero-VERSION-PLATFORM.tar.gz (or .zip) or pass --version and --platform\n"); return 2; }
      const crypto::KeyPair* ok = auth::owner_key(); if (!ok) { fprintf(stderr, "no owner key found (--owner-key FILE, $SYNCZERO_OWNER_KEY, ~/.synczero/owner.key): only the owner can put a release into the swarm\n"); return 1; }
#ifdef _WIN32
      if (numc.empty()) numc = numerics_class();   // (a Windows owner: the package is checked in CI to compute what this program computes)
#endif
      if (numc.empty() && plat != update::platform_name()) { numc = numerics_class(); fprintf(stderr, "(the package is for %s and cannot be run here: its arithmetic class is taken to be this program's, %s - the release build checks that)\n", plat.c_str(), numc.c_str()); }
      if (numc.empty()) {   // what arithmetic does the program in the package compute? Unpack it and ask it.
        char tmpl[] = "/tmp/synczero-release-XXXXXX"; if (!mkdtemp(tmpl)) { perror("mkdtemp"); return 1; } const std::string td = tmpl; std::string said;
        if (update::run({"tar", "-xzf", A[2], "-C", td, "--no-same-owner"})) for (auto& e : std::filesystem::directory_iterator(td)) if (e.is_directory()) update::run({e.path().string() + "/synczero", "version"}, &said);
        std::filesystem::remove_all(td); const size_t a = said.find("arithmetic: "); if (a != std::string::npos) { std::istringstream is(said.substr(a + 12)); is >> numc; }
        if (numc.empty()) { fprintf(stderr, "cannot tell which arithmetic the package computes (its program does not run here): pass --numerics portable-1\n"); return 1; }
      }
      const update::Manifest m = update::Manifest::make(*ok, ver, plat, numc, pkg); if (!m.well_formed()) { fprintf(stderr, "version, platform or arithmetic class has a character that does not belong in a release name\n"); return 2; }
      try { const std::string r = auth::admin_call(resolve_http(opt("--master", "")), "/admin/update", m.line() + "\n" + pkg); Json j = Json::parse(r);
        if (!j.get("ok").b) { fprintf(stderr, "refused: %s\n", j.get("message").s.c_str()); return 1; }
        printf("release %s (%s, arithmetic %s, %.1f MB) is in the swarm: %s\n(watch it spread: synczero ctl status - the UPDATE line)\n", ver.c_str(), plat.c_str(), numc.c_str(), pkg.size() / 1e6, j.get("message").s.c_str()); return 0;
      } catch (std::exception& e) { fprintf(stderr, "%s\n", e.what()); return 1; }
    }
    if (A[0] == "logrotate") {   // synczero logrotate FILE...: each file longer than SYNCZERO_LOG_MAX (default 64M) is copied to FILE.1 (older: .2 ...; SYNCZERO_LOG_KEEP, default 3) and truncated in place - for logs of programs that hold them open (nohup ... >> FILE)
      for (size_t i = 1; i < A.size(); i++) if (logrotate::rotate_if_big(A[i])) printf("rotated %s\n", A[i].c_str()); return 0; }
    if (A[0] == "link") {   // synczero link --host PUBLIC_HOST --port WORKER_PORT [--dir NODE_DIR]: the join link of THIS node as a seed - hand it to whoever should join: they check that the node they reach has this node's key
      const std::string host = opt("--host", ""), dir = opt("--dir", auth::home_dir() + "/.synczero/worker"); const int port = (int)optd("--port", 0); crypto::KeyPair k;
      if (host.empty() || port <= 0) { fprintf(stderr, "usage: synczero link --host PUBLIC_HOST --port WORKER_PORT [--dir NODE_DIR]\n  PUBLIC_HOST: what you gave the node as --advertise; WORKER_PORT: its --port; the node's key is in NODE_DIR/node.key\n"); return 2; }
      if (!auth::load_key(dir + "/node.key", k)) { fprintf(stderr, "no node key in %s/node.key (start the node once, or give --dir)\n", dir.c_str()); return 1; }
      printf("synczero://%s:%d/%s\n", host.c_str(), port, crypto::hex(k.pk, 32).c_str()); return 0;
    }
    if (A[0] == "version") {
      printf("synczero %s\narithmetic: %s (%s)\n", SYNCZERO_VERSION, numerics_class().c_str(), numerics_build().c_str());
      puts(formats::describe().c_str());   // (what an update asks the new program: which formats it reads)
      if (!numerics_verified()) printf("THIS BUILD DOES NOT COMPUTE THE REFERENCE ARITHMETIC (self-test hash %s, expected %016llx): it would refuse to join a swarm.\n", numerics_class().substr(numerics_class().find('!') + 1).c_str(), (unsigned long long)kNumericsFingerprint);
      return 0;
    }
    if (A[0] == "leader") {   // where is the leader of the swarm on this network?
      auto v = beacon::discover(3.5, false); if (v.empty()) { fprintf(stderr, "no swarm announced itself on this network\n"); return 1; }
      for (auto& i : v) printf("leader  term %lu  API http://%s:%d  control %s:%d  (swarm %s)\n", i.term, i.http_host.c_str(), i.http_port, i.ctl_host.c_str(), i.ctl_port, i.swarm_id.substr(0, 8).c_str());
      if (v.size() > 1) fprintf(stderr, "WARNING: more than one swarm announces itself on this network - there must be only one\n");
      return 0;
    }
    if (A[0] == "master") {   if (!require_verified_numerics()) return 3;   // control port for workers + the public HTTP API (Anthropic/OpenAI/admin) on --http. Started by hand to create a swarm's first leader, or by a worker that won an election (--child).
      const std::string mdir = opt("--dir", ""); bool child = false; for (auto& a : A) if (a == "--child") child = true;
      Master m(mdir); DistBackend be(m); std::string host = opt("--host", "127.0.0.1"), name = opt("--name", "synczero-0"); int http = (int)optd("--http", net::default_http_port());
      for (auto& a : A) if (a == "--batch") m.set_batching(true);
      m.set_host_node(opt("--node-id", ""));   // set when a node runs this master: requests from this machine are that node's operator's
      unsigned long term = (unsigned long)optd("--term", 0);
      if (child) os::die_with_parent();   // the master role ends with the worker that runs it
      else {
        unsigned long seen = 0; std::string where;
        if (other_leader_alive(mdir, m.swarm_id(), seen, where)) {
          fprintf(stderr, "a leader (term %lu) is already running at %s: this swarm does not need another master here. Add this machine as a worker instead: synczero worker --master %s ...\n", seen, where.c_str(), where.c_str()); return 2; }
        if (term == 0) term = std::max(m.term(), seen) + 1;
      }
      m.set_term(term); m.set_announce_file(opt("--announce", "")); m.set_advertise(opt("--advertise", ""));
      Server srv(be, name); std::thread([&] { srv.run(host, http); }).detach();
      for (int i = 0; i < 100 && srv.port() == 0; i++) std::this_thread::sleep_for(std::chrono::milliseconds(50));
      m.set_info(host, srv.port());
      m.run(host, (int)optd("--port", net::default_ctl_port())); return 0;
    }
    if (A[0] == "worker") {
      sig::block_stop_signals();   // before any thread exists: the node's stop signals are taken by one thread (src/signals.hpp)
      set_threads((int)optd("--threads", 2)); if (!require_verified_numerics()) return 3;   // (the quota first, the signals first: the self-test starts the thread pool)
      // The whole interface of a volunteer worker: where the master is and what this machine offers. Everything else is automatic:
      // identity (a random ID kept in the data directory), data directory, port, address, priority.
      std::string mh = opt("--master", ""); auto cpos = mh.rfind(':');
      const size_t kDisk = 8000000000ull, kRam = 1000000000ull;   // test-phase budgets (8 GB disk, 1 GB RAM per worker) unless --force-quota
      bool force = false, prefetch = false, nomaster = false; for (auto& a : A) { if (a == "--force-quota") force = true; if (a == "--prefetch") prefetch = true; if (a == "--no-master") nomaster = true; }
      const std::string disk_arg = opt("--disk", opt("--quota", "8G"));   // --quota is the old name of --disk
      size_t disk = parse_size(disk_arg), ram = parse_size(opt("--ram", "1G"));
      if ((disk == 0 || disk > kDisk) && !force) { fprintf(stderr, "worker disk quota clamped to 8G (asked for %s; pass --force-quota to override)\n", disk_arg.c_str()); disk = kDisk; }
      if ((ram == 0 || ram > kRam) && !force) { fprintf(stderr, "worker RAM quota clamped to 1G (asked for %s; pass --force-quota to override)\n", opt("--ram", "unlimited").c_str()); ram = kRam; }
      const std::string home_s = os::home_dir(); const char* home = home_s.c_str();
      WorkerOpts wo; wo.name = opt("--name", ""); wo.host = opt("--host", ""); wo.advertise = opt("--advertise", ""); wo.port = (int)optd("--port", 0);
      { const std::string wb = opt("--write-budget", "auto"); wo.write_budget = wb == "auto" ? -1 : (long long)parse_size(wb); }   // bytes per 24 h for deferrable writes; 0 = unlimited
      wo.ram_dir = opt("--ram-dir", ""); wo.api_port = A.end() != std::find(A.begin(), A.end(), "--no-api") ? -1 : (int)optd("--api-port", 0); wo.api_host = opt("--api-host", "");
      for (auto& a : A) if (a == "--api-admin") wo.api_admin = true; wo.ram_idle_s = (int)optd("--ram-idle", 600);
      wo.dir = opt("--dir", std::string(home && *home ? home : ".") + "/.synczero/worker"); wo.nice = (int)optd("--nice", 10);
      wo.eligible = !nomaster; wo.relay = opt("--relay", ""); wo.no_inbound = has_flag("--no-inbound"); wo.upnp = !has_flag("--no-upnp") && !getenv("SYNCZERO_NO_UPNP"); wo.upnp_force = has_flag("--upnp"); wo.http_map = (int)optd("--http-port", 0); if (!wo.relay.empty()) wo.eligible = false;   // reached through a relay (src/relay.hpp): it dials out only and cannot lead
      wo.ctl_port = (int)optd("--control-port", 0);
      { const std::string jn = opt("--join", "");   // --join HOST:PORT: the address of any node of the swarm that this computer can reach (its worker port, e.g. a seed on the internet). It says who leads; this node then takes part THROUGH it (a relay), as a computer behind a home router must.
        if (!jn.empty()) {
          std::string jaddr = jn, seedkey = opt("--seed-key", "");   // a link: synczero://HOST:PORT/<the seed's key>: the node at that address must have that key (a secure handshake proves it), whatever DNS or an address on the way says
          if (jaddr.rfind("synczero://", 0) == 0) { jaddr = jaddr.substr(11); const size_t sl = jaddr.find('/'); if (sl != std::string::npos) { seedkey = jaddr.substr(sl + 1); jaddr = jaddr.substr(0, sl); } }
          if (!seedkey.empty() && (seedkey.size() != 64 || seedkey.find_first_not_of("0123456789abcdef") != std::string::npos)) { fprintf(stderr, "--join: the key in the link must be 64 hexadecimal characters (the seed's public key; `synczero link` makes the link)\n"); return 2; }
          const size_t jc = jaddr.rfind(':'); if (jc == std::string::npos || atoi(jaddr.c_str() + jc + 1) <= 0) { fprintf(stderr, "--join: expected HOST:PORT or a link (synczero://HOST:PORT/KEY), got '%s'\n", jn.c_str()); return 2; }
          if (seedkey.empty()) fprintf(stderr, "(no key in the address: whoever answers at %s is believed. A link from the owner - synczero link - names the node that must answer.)\n", jaddr.c_str());
          if (!mh.empty() || has_flag("--new")) { fprintf(stderr, "--join joins the swarm of that node: do not combine it with --master or --new\n"); return 2; }
          std::string leader, swarm; unsigned long term = 0;
          for (int tries = 0; tries < 30 && leader.empty(); tries++) {
            const net::Reply r = net::rpc(jaddr.substr(0, jc), atoi(jaddr.c_str() + jc + 1), "WHO", nullptr, 4000, 6000, seedkey);
            if (!r.ok && !seedkey.empty() && r.line.find("secure handshake failed") != std::string::npos) { fprintf(stderr, "--join: the node at %s does not have the key in the link (%.16s...): it is not the seed this link names. Nothing is sent to it.\n", jaddr.c_str(), seedkey.c_str()); return 1; }
            if (r.ok) { std::istringstream is(r.line); std::string ok, hp, http; is >> ok >> term >> hp >> http >> swarm; if (term > 0 && hp.find(':') != std::string::npos && hp.rfind("127.", 0) != 0) leader = hp; else if (term > 0 && hp.rfind("127.", 0) == 0) { fprintf(stderr, "--join: %s knows the leader only as %s (a loopback address): the node that leads must be started with --advertise <its public address>\n", jn.c_str(), hp.c_str()); return 1; } }
            if (leader.empty()) { if (tries == 0) fprintf(stderr, "asking %s who leads the swarm ...\n", jaddr.c_str()); std::this_thread::sleep_for(std::chrono::seconds(2)); }
          }
          if (leader.empty()) { fprintf(stderr, "--join: %s does not answer, or does not know a leader yet\n", jaddr.c_str()); return 1; }
          mh = leader; cpos = mh.rfind(':'); fprintf(stderr, "joining the swarm (%.8s): its leader is at %s%s\n", swarm.c_str(), leader.c_str(), has_flag("--direct") ? "" : (", and this node takes part through " + jaddr + " (a relay: it needs no open port)").c_str());
          if (!has_flag("--direct")) { wo.relay = jaddr; wo.relay_key = seedkey; wo.eligible = false; }
        } }
      wo.helper_port = (int)optd("--helper-port", 7300); wo.feed = has_flag("--feed"); wo.feed_python = opt("--feed-python", ""); wo.feed_piece = opt("--feed-piece", "64M"); wo.feed_cap = opt("--feed-cap", ""); wo.int8_gate_every_h = optd("--int8-gate-every", 24); wo.expert_profile_every_h = optd("--expert-profile-every", 24); wo.backup_dir = opt("--backup-dir", ""); wo.backup_every_h = optd("--backup-every", 24); wo.backup_keep = (int)optd("--backup-keep", 3); wo.backup_corpus = has_flag("--backup-corpus");
      wo.always_on = has_flag("--always-on"); wo.autoupdate = !has_flag("--no-autoupdate"); wo.location = opt("--location", "");
      // THERE IS ONE KIND OF NODE, AND ONE SWARM. A node stores shards, computes, may take the master role, serves the dashboard and the API. The swarm has one model and
      // every node is in it: a machine is either a node or does not use the swarm. `--new` (with the model's flags, as for cluster-init) CREATES the swarm - once, when there
      // is none; a swarm that already announces itself makes it an error, because there is only one. Every other node only says what it offers and finds the swarm by
      // itself. A node that holds the swarm's state (it created or led it) and finds nobody leading resumes it on its own.
      const bool is_new = has_flag("--new");
      if (is_new && nomaster) { fprintf(stderr, "--new: the node that creates the swarm must be able to lead it (drop --no-master)\n"); return 2; }
      if (is_new && !mh.empty()) { fprintf(stderr, "--new creates the swarm, --master joins one: use one of them\n"); return 2; }
      const bool holds_state = std::filesystem::exists(wo.dir + "/master-state/master.txt");
      if (mh.empty()) {   // no master given: the leader announces itself on the local network
        std::string want_id; { std::ifstream f(wo.dir + "/swarm.id"); f >> want_id; }   // a directory that belongs to the swarm only follows it
        const bool after_update = getenv("SYNCZERO_AFTER_UPDATE") != nullptr; os::unset_env("SYNCZERO_AFTER_UPDATE"); const auto t_start = std::chrono::steady_clock::now();
        for (;;) {
          std::vector<beacon::Info> m; for (auto& i : beacon::discover(4.0, false)) if (want_id.empty() || i.swarm_id == want_id) m.push_back(i);   // (the whole window: a swarm announces every 2 s, and a second one must be heard before this node decides)
          if (m.size() == 1) {
            if (is_new && want_id.empty()) { fprintf(stderr, "there is already a swarm on this network (its leader is at %s:%d). There is only ONE swarm: start this node without --new and it joins it.\n", m[0].ctl_host.c_str(), m[0].ctl_port); return 2; }
            wo.master_host = m[0].ctl_host; wo.master_port = m[0].ctl_port; fprintf(stderr, "found the swarm (%.8s), leader at %s:%d\n", m[0].swarm_id.c_str(), wo.master_host.c_str(), wo.master_port); break; }
          if (m.size() > 1) { std::string l; for (auto& i : m) l += " " + i.swarm_id.substr(0, 8); fprintf(stderr, "more than one swarm announces itself on this network (%s): there must be only one. Stop the others, or choose a leader with --master HOST:PORT.\n", l.substr(1).c_str()); return 2; }
          if (holds_state && !nomaster && after_update && std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() < 25.0) { fprintf(stderr, "restarted by an update: looking for the swarm's leader (the other nodes may be electing one) ...\n"); continue; }
          if (holds_state && !nomaster) {   // nobody leads: this node has the swarm's state, so it takes over after the usual silence (an election of one)
            wo.master_host = "127.0.0.1"; wo.master_port = net::default_ctl_port(); fprintf(stderr, "no swarm announces itself, but this node holds the state of one: it will lead it again\n"); break; }
          if (is_new) {   // nothing there: create it. (A random pause and one more look first: two nodes started together must not both create the swarm.)
            static std::mt19937 rng{std::random_device{}()}; std::this_thread::sleep_for(std::chrono::milliseconds(std::uniform_int_distribution<int>(0, 2000)(rng)));
            if (!beacon::discover(2.5, false).empty()) continue;   // somebody else created it meanwhile: the loop above now tells this node so
            Config c; c.d = (int)optd("--d", 64); c.layers = (int)optd("--layers", 4); c.heads = (int)optd("--heads", 4); c.ctx = (int)optd("--ctx", 64); c.ff = (int)optd("--ff", 4 * c.d); apply_arch(c);
            const int R = (int)optd("--replication", 2);
            std::string owner_pk; std::filesystem::create_directories(wo.dir);
            if (!has_flag("--no-owner")) owner_pk = make_owner_key(opt("--owner-key-out", wo.dir + "/owner.key"));
            const std::string tokt = tokenizer_option(c);   // (the model's vocabulary is the tokenizer's)
            Master::create(wo.dir + "/master-state", c, R, (uint64_t)optd("--seed", 1), owner_pk, tokt);
            wo.lead_now = true; wo.http_hint = opt("--http-port", std::to_string(net::default_http_port())); wo.master_host = "127.0.0.1"; wo.master_port = net::default_ctl_port();
            fprintf(stderr, "no swarm found: creating it (%zu parameters, %zu shards, replication %d); this node leads it and is a worker like any other\n", count_params(c), shard_names(c).size(), R);
            break; }
          fprintf(stderr, "no swarm has announced itself on this network yet - waiting (give --master HOST:PORT, or start the swarm with --new and the model's size)\n");
        }
      } else if (cpos == std::string::npos) { wo.master_host = mh; wo.master_port = net::default_ctl_port(); } else { wo.master_host = mh.substr(0, cpos); wo.master_port = atoi(mh.c_str() + cpos + 1); }
      wo.disk_quota = disk; wo.ram_quota = ram; wo.prefetch = prefetch;
      wo.policy = opt("--ram-policy", "scan") == "lru" ? ShardCache::Policy::Lru : ShardCache::Policy::Scan; wo.threads = (int)optd("--threads", 2); wo.kv_frac = optd("--kv-max", 0.5);
      set_threads(wo.threads); Worker(wo).run(); return 0;
    }
    if (A[0] == "pull") return cmd_pull(A.size() > 1 ? A[1] : "", resolve_http(opt("--master", "")));
    if (A[0] == "dtrain") {   // distributed training over the worker pipeline
      sig::block_stop_signals(); sig::on_stop([] { DistTrainer::request_stop(); });   // (a standing run is stopped by SIGINT / SIGTERM: taken by one thread, so no request of the run is interrupted)
      if (!require_verified_numerics()) return 3;   // (after the signals are taken: the self-test starts the thread pool)
      if (has_flag("--supervised")) os::die_with_parent();   // run by a node (the swarm trains by itself): it ends with that node
      DTrainOpts o; o.trainer = opt("--trainer-id", "");
      if (o.trainer.empty()) { char hn[128] = "host"; gethostname(hn, sizeof hn - 1); o.trainer = std::string("t-") + hn + "-" + std::to_string(os::user_tag()); }
      // (a run is named after its machine and user: running the same command again after a crash is the SAME trainer, it takes over at once; another machine's run waits for the first to be gone)
      o.master = resolve_http(opt("--master", "")); o.data = opt("--data", ""); o.steps = (int)optd("--steps", 100); o.batch = (int)optd("--batch", 8);
      o.lr = (float)optd("--lr", 3e-3); o.seed = (uint64_t)optd("--seed", 42); o.log_every = (int)optd("--log-every", 1); o.retries = (int)optd("--retries", 6); o.stop_after = (int)optd("--stop-after", 0);
      o.snapshot_every = (int)optd("--snapshot-every", 100); o.reattach_s = (int)optd("--reattach", 300); o.rescan_s = (int)optd("--rescan", 60); for (auto& a : A) if (a == "--grow") o.grow = true; o.grow_max_layers = (int)optd("--grow-max-layers", 0); o.grow_every = (int)optd("--grow-every", 500); o.grow_free = optd("--grow-free", 0.35); o.grow_gain = optd("--grow-gain", 0.01); o.repair_every_s = (int)optd("--repair-every", 120); o.split_balance = optd("--split-balance", 2.0); o.split_every = (int)optd("--split-every", 2000); o.constant_lr = opt("--lr-schedule", "cosine") == "constant"; o.microbatches = (int)optd("--microbatches", 1); { const std::string dps = opt("--dp", (o.steps <= 0 && !getenv("SYNCZERO_NO_HELPERS")) ? "auto" : "1"); o.dp = dps == "auto" ? 0 : std::max(1, atoi(dps.c_str())); } for (auto& a : A) { if (a == "--no-ram") o.ram = false; else if (a == "--no-chain") o.chain = false; else if (a == "--no-yield") o.yield = false; }   // (a standing run uses every complete copy of the model there is: a computer that simply joins helps; a run with --steps N does what it is told)
      return DistTrainer(o).run();
    }
    if (A[0] == "push") return cmd_push(A.size() > 1 ? A[1] : "", resolve_http(opt("--master", "")));
    if (A[0] == "data") return cmd_data(resolve_http(opt("--master", "")));
    if (A[0] == "tokenizer") return cmd_tokenizer();
    if (A[0] == "int8" && A.size() > 1 && A[1] == "gate") return cmd_int8_gate();
    if (A[0] == "experts" && A.size() > 1 && A[1] == "profile") return cmd_experts_profile();
    if (A[0] == "islands" && A.size() > 1 && A[1] == "replay") return cmd_islands_replay();
    if (A[0] == "islands" && A.size() > 1 && A[1] == "aggregate") return cmd_islands_aggregate();
    if (A[0] == "islands" && A.size() > 1 && A[1] == "serve") return cmd_islands_serve();   // training over slow links (experimental)
    if (A[0] == "island") return cmd_island();
    if (A[0] == "backup") return cmd_backup();
    if (A[0] == "restore") return cmd_restore();
    if (A[0] == "ctl") {  // synczero ctl HOST:HTTPPORT status | health | replication N
      const bool has_addr = A[1].find(':') != std::string::npos; const size_t k = has_addr ? 2 : 1;   // "ctl status" finds the leader on the network by itself
      std::string what = A.size() > k ? A[k] : "status"; std::string addr;
      try { addr = resolve_http(has_addr ? A[1] : ""); }
      catch (std::exception&) { if (!has_addr && (what == "status" || what == "health") && print_hibernation(node_dir_for_status())) return what == "health" ? 3 : 0; throw; }   // nothing awake, but this machine keeps the model: hibernation
      if (what == "replication") {   // ctl replication N: the fixed factor | ctl replication auto [MAX]: every node that can hold the whole model keeps a copy, up to MAX nodes (default 100) | ctl replication fixed: only the fixed factor
        if (A[k + 1] == "auto") { printf("%s\n", auth::admin_call(addr, "/admin/replication", "{\"auto\":true,\"max\":" + std::string(k + 2 < A.size() && A[k + 2].rfind("--", 0) != 0 ? A[k + 2] : "0") + "}").c_str()); return 0; }
        if (A[k + 1] == "fixed") { printf("%s\n", auth::admin_call(addr, "/admin/replication", "{\"auto\":false}").c_str()); return 0; }
        printf("%s\n", auth::admin_call(addr, "/admin/replication", "{\"replication\":" + A[k + 1] + "}").c_str()); return 0; }
      if (what == "accounts") {   // synczero ctl [HOST:HTTP] accounts [--json]: who holds how many tokens
        if (A.size() > k + 3 && A[k + 1] == "credit") { Json c = Json::object(); c.set(A[k + 2], atof(A[k + 3].c_str())); printf("%s\n", auth::admin_call(addr, "/admin/credit", Json::object().set("credits", c).dump()).c_str()); return 0; }
        Json st = Json::parse(http_call(addr, "GET", "/status")); const auto& b = st.get("budget");
        for (size_t i = k + 1; i < A.size(); i++) if (A[i] == "--json") { printf("%s\n", b.dump().c_str()); return 0; }
        printf("%ld accounts (%ld browsers); earned %.0f, spent %.0f tokens; earn rate %.2f, prompt cost %.2f\n", (long)b.get("accounts").num(), (long)b.get("web_accounts").num(), b.get("earned_total").num(), b.get("spent_total").num(), b.get("earn_rate").num(), b.get("prompt_cost").num());
        for (auto& x : b.get("nodes").a) printf("  %-14s %-5s balance %8.0f | earned %8.0f | spent %8.0f | %ld packages | %ld questions, %ld refused\n", x.get("label").s.empty() ? x.get("id").s.substr(0, 14).c_str() : x.get("label").s.c_str(), x.get("kind").s.c_str(), x.get("balance").num(), x.get("earned").num(), x.get("spent").num(), (long)x.get("packages").num(), (long)x.get("requests").num(), (long)x.get("refused").num());
        return 0;
      }
      if (what == "budget") {   // synczero ctl [HOST:HTTP] budget [capacity N|auto] [train-reserve F] [burst S] [ramp S] [prompt-cost F]: the fair-use policy (the owner's)
        Json b = Json::object(); bool any = false;
        for (size_t i = k + 1; i + 1 < A.size(); i += 2) {
          const std::string key = A[i], v = A[i + 1]; const double num = v == "auto" ? 0 : atof(v.c_str()); any = true;
          if (key == "capacity") b.set("capacity", num); else if (key == "train-reserve") b.set("train_reserve", num);
          else if (key == "burst") b.set("burst_s", num); else if (key == "ramp") b.set("ramp_s", num); else if (key == "prompt-cost") b.set("prompt_cost", num); else if (key == "earn-rate") b.set("earn_rate", num); else if (key == "owner-free") b.set("owner_free", v == "on" || v == "1" || v == "yes"); else if (key == "lan-free") b.set("lan_free", v == "on" || v == "1" || v == "yes"); else { fprintf(stderr, "unknown budget setting '%s'\n", key.c_str()); return 2; }
        }
        if (!any) { print_cluster(Json::parse(http_call(addr, "GET", "/status"))); return 0; }
        printf("%s\n", auth::admin_call(addr, "/admin/budget", b.dump()).c_str()); return 0;
      }
      if (what == "trainer") {   // synczero ctl [HOST:HTTP] trainer [list | allow NODE | remove NODE]: which nodes may train besides the owner's (the owner allows a node, e.g. one that runs around the clock)
        const std::string sub = A.size() > k + 1 ? A[k + 1] : "list";
        if (sub == "allow" || sub == "remove") {
          if (A.size() <= k + 2) { fprintf(stderr, "usage: synczero ctl trainer allow NODE | remove NODE   (NODE: the node's ID, or the start of it, as ctl status shows it)\n"); return 2; }
          const std::string who = A[k + 2]; Json r = Json::parse(auth::admin_call(addr, "/admin/trainer", Json::object().set(sub, who).dump()));
          if (!r.get("ok").b) { fprintf(stderr, "%s\n", r.get("message").s.c_str()); return 1; }
          if (sub == "allow") printf("node %s may train from now on: the owner's key is not needed on it. It signs training runs with its own key and nothing else (no push, no corpus, no policy); `synczero ctl trainer remove %s` takes it back\n", net::disp(r.get("node").s).c_str(), who.c_str());
          else printf("node %s may not train any more (a run it has started ends at its next lease)\n", net::disp(r.get("node").s).c_str());
          return 0;
        }
        Json st = Json::parse(http_call(addr, "GET", "/status")); const auto& tl = st.get("master").get("trainers").a;
        if (tl.empty()) printf("no node has been allowed to train: only the owner's key trains (synczero ctl trainer allow NODE)\n");
        else { printf("nodes the owner allowed to train (besides the owner's key):\n"); for (auto& e : tl) printf("  %s  (key %.16s...)\n", e.get("label").s.c_str(), e.get("pk").s.c_str()); }
        return 0;
      }
      if (what == "train") {   // synczero ctl [HOST:HTTP] train [on [OPTIONS] | off | status]: should the swarm train by itself?
        const std::string sub = A.size() > k + 1 ? A[k + 1] : "status";
        if (sub == "on" || sub == "off") {
          std::string args; for (size_t i = k + 2; i < A.size(); i++) { if (A[i] == "--owner-key" || A[i] == "--master") { i++; continue; } args += (args.empty() ? "" : " ") + A[i]; }
          std::string why; if (sub == "on" && !intent::valid(intent::normalize(args), why)) { fprintf(stderr, "ctl train on: %s\n", why.c_str()); return 2; }
          Json r = Json::parse(auth::admin_call(addr, "/admin/intent", Json::object().set("on", sub == "on").set("args", intent::normalize(args)).dump()));
          if (!r.get("ok").b) { fprintf(stderr, "%s\n", r.get("message").s.c_str()); return 1; }
          if (sub == "off") { printf("the swarm no longer trains by itself: the trainer ends with a final snapshot and the model stays as it is\n"); return 0; }
          Json st = Json::parse(http_call(addr, "GET", "/status")); const long able = (long)st.get("life").get("trainer_nodes").num();
          printf("the swarm trains by itself from now on%s%s: whenever the model is whole, a node that holds the owner's key keeps one trainer running - also after the whole swarm was switched off and on again\n", args.empty() ? "" : " with ", intent::normalize(args).c_str());
          if (!able) printf("note: no running node holds the owner's key (<dir>/owner.key): training starts when one is up\n");
          if (st.get("data").get("shards").num() == 0) printf("note: the swarm holds no corpus yet: synczero data add FILE\n");
          return 0;
        }
        Json st = Json::parse(http_call(addr, "GET", "/status")); const Json& lf = st.get("life"); const Json& tr = st.get("training");
        printf("the swarm %s%s\n", lf.get("train_intent").b ? "trains by itself" : "does not train by itself", lf.get("train_intent").b ? (" (" + (lf.get("train_args").s.empty() ? std::string("default options") : lf.get("train_args").s) + ")").c_str() : " (synczero ctl train on)");
        printf("state: %s | training: %s", lf.get("state").s.c_str(), lf.get("training").s.c_str());
        if (tr.get("active").b) printf(" (trainer %s, step %ld, loss %.3f)", tr.get("trainer").s.c_str(), (long)tr.get("step").num(), tr.get("loss").num());
        printf(" | nodes that can run the trainer: %ld, running one: %ld\n", (long)lf.get("trainer_nodes").num(), (long)lf.get("trainers_running").num());
        if (!lf.get("note").s.empty()) printf("%s\n", lf.get("note").s.c_str());
        return 0;
      }
      if (what == "serve" && k + 2 < A.size() && A[k + 1] == "experts") { const bool all = A[k + 2] == "all"; printf("%s\n", auth::admin_call(addr, "/admin/serve", std::string("{\"experts\":") + (all ? "0" : std::to_string(atoi(A[k + 2].c_str()))) + "}").c_str()); return 0; }   // answer each request with the experts its prompt needs most (the profile says which), the others are not asked; `all`: every expert
      if (what == "serve" && k + 2 < A.size() && A[k + 1] == "int8-every") { printf("%s\n", auth::admin_call(addr, "/admin/serve", std::string("{\"every_h\":") + A[k + 2] + "}").c_str()); return 0; }   // synczero ctl serve int8-every HOURS (default 6)
      if (what == "serve" && k + 2 < A.size() && A[k + 1] == "int8" && (A[k + 2] == "on" || A[k + 2] == "off")) { printf("%s\n", auth::admin_call(addr, "/admin/serve", std::string("{\"int8\":") + (A[k + 2] == "on" ? "true" : "false") + "}").c_str()); return 0; }   // serve the model from its int8 copies (default) or in float32
      if (what == "corpus") {   // synczero ctl [HOST:HTTP] corpus [limit SIZE|auto|off] [retire-after EPOCHS] [now]: how much text the swarm may hold, and when the oldest used chunks make room
        std::string body = "{"; for (size_t i = k + 1; i < A.size(); i++) { if (A[i] == "limit" && i + 1 < A.size()) { body += std::string(body.size() > 1 ? "," : "") + "\"cap\":\"" + A[++i] + "\""; } else if (A[i] == "retire-after" && i + 1 < A.size()) { body += std::string(body.size() > 1 ? "," : "") + "\"epochs\":" + A[++i]; } else if (A[i] == "now") body += std::string(body.size() > 1 ? "," : "") + "\"now\":true"; } body += "}";
        if (body.size() > 2) auth::admin_call(addr, "/admin/corpus", body);
        const Json d = Json::parse(http_call(addr, "GET", "/status")).get("data"); const Json& c = d.get("corpus");
        printf("corpus: %ld chunks, %s; limit %s (%s); the training has sampled %.2f times its size; chunks are retired (oldest first, only when over the limit) once sampled %.1f times their size; retired so far: %ld chunks, %s\n", (long)d.get("shards").num(), hs(d.get("bytes").num()).c_str(),
               c.get("cap_bytes").num() > 0 ? hs(c.get("cap_bytes").num()).c_str() : "none", c.get("cap_setting").s.c_str(), c.get("used_epochs").num(), c.get("retire_epochs").num(), (long)c.get("retired_chunks").num(), hs(c.get("retired_bytes").num()).c_str()); return 0; }
      if (what == "nodes") {   // synczero ctl [HOST:HTTP] nodes [--json]: what the leader has seen of every node by its ID - when it came, how often it came back, how much of the last day and week it was online, how long a request to its peers takes, how fast it computes
        const std::string raw = http_call(addr, "GET", "/nodes/ledger"); if (has_flag("--json")) { printf("%s\n", raw.c_str()); return 0; }
        const Json l = Json::parse(raw); printf("%-10s %-8s %-17s %8s %9s %7s %7s %9s %9s %9s\n", "node", "state", "first seen", "sessions", "this one", "up 24h", "up 7d", "rtt ms", "rtt p95", "speed");
        for (auto& n : l.get("nodes").a) { char fs[24] = "-"; const time_t t = (time_t)n.get("first_seen").num(); struct tm tmv; if (t > 0 && os::local_time(t, &tmv)) strftime(fs, sizeof fs, "%Y-%m-%d %H:%M", &tmv); const double ss = n.get("session_s").num();
          printf("%-10s %-8s %-17s %8ld %9s %6.1f%% %6.1f%% %9.1f %9.0f %9.1f\n", n.get("label").s.c_str(), n.get("state").s.c_str(), fs, (long)n.get("sessions").num(), ss > 0 ? dur(ss).c_str() : "-", 100 * n.get("availability_24h").num(), 100 * n.get("availability_7d").num(), n.get("rtt_ms").num(), n.get("rtt_p95_ms").num(), n.get("speed").num()); }
        return 0; }
      if (what == "int8gate") {   // synczero ctl [HOST:HTTP] int8gate [on | off]: serve an int8 copy only after it was measured against its float32 original (the seed does that daily)
        if (k + 1 < A.size() && (A[k + 1] == "on" || A[k + 1] == "off")) { printf("%s\n", auth::admin_call(addr, "/admin/int8gate", std::string("{\"mode\":\"") + A[k + 1] + "\"}").c_str()); return 0; }
        const Json g = Json::parse(http_call(addr, "GET", "/status")).get("serving").get("int8_gate"); printf("int8 gate: %s; last measured version %ld: float32 %.4f, int8 %.4f bits per byte (%+.2f%%): %s\n", g.get("on").b ? "ON" : "off", (long)g.get("version").num(), g.get("f32_bpb").num(), g.get("int8_bpb").num(), 100 * g.get("gap").num(), g.get("version").num() < 0 ? "never measured" : g.get("ok").b ? "approved" : "rejected"); return 0; }
      if (what == "cool" && k + 1 < A.size() && (A[k + 1] == "on" || A[k + 1] == "off")) { printf("%s\n", auth::admin_call(addr, "/admin/cool", std::string("{\"on\":") + (A[k + 1] == "on" ? "true" : "false") + "}").c_str()); return 0; }   // automatic corpus cooling (on by default)
      if (what == "experts") {   // synczero ctl [HOST:HTTP] experts: how evenly the router uses the experts (token slots per expert and block, since the nodes started)
        if (has_flag("--raw")) { printf("%s\n", auth::admin_call(addr, "/admin/experts", "{}").c_str()); return 0; }   // (the counts themselves, as the leader has them)
        Json r = Json::parse(auth::admin_call(addr, "/admin/experts", "{}")); const int E = (int)r.get("experts").num(); if (E < 2) { puts("this swarm's model has no experts (grow it with: ctl grow --experts N)"); return 0; }
        printf("%d experts, top-%d; token slots per expert since the nodes started (balance 1.0 = perfectly even, %d = one expert does everything)\n", E, (int)r.get("topk").num(), E);
        for (auto& L : r.get("layers").a) { printf("  block %d  balance %.2f  |", (int)L.get("layer").num(), L.get("balance").num()); const double sum = std::max(1.0, L.get("slots").num()); for (auto& c : L.get("counts").a) printf(" %4.1f%%", 100.0 * c.num() / sum); printf("\n"); }
        if (r.get("layers").a.empty()) puts("  (nothing has been computed yet)");
        return 0;
      }
      if (what == "forgive" && k + 1 < A.size()) { printf("%s\n", auth::admin_call(addr, "/admin/forgive", "{\"node\":\"" + A[k + 1] + "\"}").c_str()); return 0; }   // the owner trusts a node again that an audit had distrusted
      if (what == "unbind" && k + 1 < A.size()) { printf("%s\n", auth::admin_call(addr, "/admin/unbind", "{\"node\":\"" + A[k + 1] + "\"}").c_str()); return 0; }
      if (what == "grow") {   // synczero ctl [HOST:HTTP] grow --add-layers N --ff NEW [--seed S]: grow the running swarm (same answers, more capacity)
        const std::string body = "{\"add_layers\":" + std::to_string((int)optd("--add-layers", 0)) + ",\"ff\":" + std::to_string((int)optd("--ff", 0)) + ",\"widen\":" + std::to_string((int)optd("--widen", 0)) + ",\"experts\":" + std::to_string((int)optd("--experts", 0)) + ",\"topk\":" + std::to_string((int)optd("--topk", 2)) + ",\"egroup\":" + std::to_string((int)optd("--expert-group", 0)) + ",\"split\":" + std::to_string((int)optd("--split-expert", -1)) + ",\"seed\":" + std::to_string((long long)optd("--seed", 1)) + "}";
        Json r = Json::parse(auth::admin_call(addr, "/admin/grow", body)); puts(r.get("message").s.c_str()); return r.get("ok").b ? 0 : 1;
      }
      if (what == "watch") {   // live view: refresh every second (Ctrl-C to quit)
        for (;;) { Json w; try { w = Json::parse(http_call(addr, "GET", "/status")); } catch (std::exception& e) { printf("\033[H\033[2Jcannot reach %s: %s\n", addr.c_str(), e.what()); fflush(stdout); std::this_thread::sleep_for(std::chrono::seconds(1)); continue; }
          printf("\033[H\033[2J"); print_cluster(w); fflush(stdout); std::this_thread::sleep_for(std::chrono::seconds(1)); }
      }
      Json s = Json::parse(http_call(addr, "GET", has_flag("--all") ? "/status/full" : "/status"));   // (a big swarm's /status lists a few hundred nodes: --all lists them all)
      if (what == "health") puts(s.get("health").s.c_str()); else { print_cluster(s); const Json& nt = s.get("network"); if (nt.get("nodes_total").num() > nt.get("nodes_listed").num() && nt.get("nodes_listed").num() > 0) printf("(%d of %d nodes are listed here: `synczero ctl status --all` lists every one)\n", (int)nt.get("nodes_listed").num(), (int)nt.get("nodes_total").num()); }
      return 0;
    }
  } catch (std::exception& e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
  if (optd("--threads", 0) > 0 && A[0] != "worker") set_threads((int)optd("--threads", 0));
  std::string cmd = A[0], dir = A[1];
  try {
    if (cmd == "init") {
      Config c; c.d = (int)optd("--d", 64); c.layers = (int)optd("--layers", 4); c.heads = (int)optd("--heads", 4);
      c.ctx = (int)optd("--ctx", 64); c.ff = (int)optd("--ff", 4 * c.d); apply_arch(c);
      std::unique_ptr<bpe::Tokenizer> tk; const std::string tkf = opt("--tokenizer", "");   // a model with a tokenizer has its vocabulary: the tokenizer's symbols
      if (!tkf.empty()) { tk = load_tokenizer(tkf, true); c.vocab = tk->vocab(); }
      int nodes = (int)optd("--nodes", 1);
      std::vector<size_t> quotas;  // --quota 500G,200G,...  (one value = same for all nodes)
      { std::string q = opt("--quota", ""); size_t pos = 0;
        while (!q.empty() && pos <= q.size()) { size_t e = q.find(',', pos); if (e == std::string::npos) e = q.size();
          std::string t = q.substr(pos, e - pos); double v = atof(t.c_str()); char u = t.empty() ? 0 : toupper(t.back());
          quotas.push_back((size_t)(v * (u == 'T' ? 1e12 : u == 'G' ? 1e9 : u == 'M' ? 1e6 : u == 'K' ? 1e3 : 1))); pos = e + 1; }
        if (quotas.size() == 1) quotas.assign(nodes, quotas[0]); }
      Cluster::create(dir, c, nodes, quotas);
      if (tk) std::filesystem::copy_file(tkf, tokenizer_file(dir), std::filesystem::copy_options::overwrite_existing);
      Cluster cl; cl.open(dir); Model m(cl.cfg, cl.resolver()); m.init_random((uint64_t)optd("--seed", 1));
      print_status(cl); if (tk) printf("tokenizer: %d symbols (hash %.16s) - the model reads and writes tokens\n", tk->vocab(), tk->hash().c_str()); return 0;
    }
    const bool mmap_weights = [] { for (auto& a : A) if (a == "--mmap-weights") return true; return false; }();
    Cluster cl; cl.open(dir, cmd == "train" && !mmap_weights);   // training keeps its weights in RAM (see Cluster::open)
    std::unique_ptr<bpe::Tokenizer> tk = load_tokenizer(tokenizer_file(dir));   // null: a byte-level model
    if (tk && tk->vocab() != cl.cfg.vocab) { fprintf(stderr, "error: %s has %d symbols but the model's vocabulary is %d\n", tokenizer_file(dir).c_str(), tk->vocab(), cl.cfg.vocab); return 1; }
    if (cmd == "status") { print_status(cl); if (tk) printf("tokenizer: %d symbols (hash %.16s)\n", tk->vocab(), tk->hash().c_str()); return 0; }
    Model m(cl.cfg, cl.resolver());
    if (has_flag("--int8") && (cmd == "sample" || cmd == "eval" || cmd == "serve")) { m.enable_int8(); fprintf(stderr, "(int8 weights: the matrices of every block and the head are quantized in memory; the model on disk is untouched)\n"); }
    if (cmd == "diff") {   // synczero diff DIR_A DIR_B : per tensor, how many weights differ (bitwise) and by how much
      Cluster cb; cb.open(A.size() > 2 ? A[2] : ""); Model mb(cb.cfg, cb.resolver()); size_t nd_total = 0;
      for (auto& sp : model_specs(cl.cfg)) {
        const float* x = m.W(sp.name); const float* y = mb.W(sp.name); size_t n = spec_numel(sp), nd = 0; double mx = 0;
        for (size_t i = 0; i < n; i++) if (memcmp(&x[i], &y[i], 4) != 0) { nd++; mx = std::max(mx, (double)std::fabs(x[i] - y[i])); }
        if (nd) printf("  %-12s %7zu of %7zu weights differ, max |difference| %.3g\n", sp.name.c_str(), nd, n, mx);
        nd_total += nd;
      }
      printf("%zu weights differ in total\n", nd_total); return 0;
    }
    if (cmd == "sum") {   // fingerprint of all weights (FNV-1a over the raw bytes): equal hash == bit-identical model
      uint64_t h = 1469598103934665603ull; size_t total = 0;
      for (auto& sp : model_specs(cl.cfg)) { const unsigned char* b = (const unsigned char*)m.W(sp.name); size_t n = spec_numel(sp); total += n; for (size_t i = 0; i < n * 4; i++) { h ^= b[i]; h *= 1099511628211ull; } }
      printf("%016llx  (%zu parameters)\n", (unsigned long long)h, total); return 0;
    }
    if (cmd == "train") {
      std::string data = load_corpus(opt("--data", ""));   // a file, or a directory of files
      const bool const_lr = opt("--lr-schedule", "cosine") == "constant";   // a warm-up and then a constant rate: what a standing dtrain run (--steps 0) uses
      int T = cl.cfg.ctx, B = (int)optd("--batch", 8), steps = (int)optd("--steps", 500); float lr0 = (float)optd("--lr", 3e-3);
      const size_t span = tk ? (size_t)bpe::span_bytes(T) : (size_t)T + 1;   // the bytes of the corpus one window needs
      if (data.size() < 4 * span) { fprintf(stderr, "need --data with at least %zu bytes\n", 4 * span); return 1; }
      size_t nval = data.size() / 20, ntr = data.size() - nval;
      const uint64_t seed = (uint64_t)optd("--seed", 42); const int log_every = (int)optd("--log-every", 25);
      const std::string ckdir = opt("--ckpt", ""), prompt = opt("--prompt", "The ");   // resumable: weights + Adam state every --ckpt-every steps
      const int ckpt_every = (int)optd("--ckpt-every", 200), val_every = (int)optd("--val-every", 0), val_windows = (int)optd("--val-windows", 64);
      std::mt19937_64 rng(42); m.zero_grads();   // rng: validation windows only; training batches are a function of (seed, step)
      auto window = [&](size_t lo, size_t hi, std::vector<int>& s) { size_t st = lo + rng() % (hi - lo - span - 1);
        if (tk) bpe::window_tokens(*tk, std::string_view(data).substr(st ? st - 1 : 0, span), st > 0, (size_t)T + 1, s); else for (int i = 0; i <= T; i++) s[i] = (unsigned char)data[st + i]; };
      auto val = [&] { std::vector<int> s(T + 1); double l = 0; for (int i = 0; i < 20; i++) { window(ntr, data.size(), s); l += m.fwd_bwd(s.data(), T, 0.f); } return l / 20; };
      // Held-out bits per byte: the SAME evenly spaced windows of the held-out tail every time, so evaluations are comparable.
      auto heldout_bpb = [&](int nwin) {   // (for a model with a tokenizer too: the nats of the T predicted tokens over the bytes they stand for)
        std::vector<int> s(T + 1); double nats = 0, bytes = 0; const size_t room = nval - span - 1;
        for (int i = 0; i < nwin; i++) { size_t st = ntr + (nwin > 1 ? room * i / (nwin - 1) : 0);
          if (tk) { const size_t cov = bpe::window_tokens(*tk, std::string_view(data).substr(st ? st - 1 : 0, span), st > 0, (size_t)T + 1, s); bytes += (double)(cov - tk->bytes_of[s[0]].size()); }
          else { for (int k = 0; k <= T; k++) s[k] = (unsigned char)data[st + k]; bytes += T; }
          nats += m.fwd_bwd(s.data(), T, 0.f) * T; }
        return nats / bytes / std::log(2.0); };
      auto hms = [](double sec) { char b[32]; long x = (long)sec; snprintf(b, sizeof b, "%ldh%02ldm", x / 3600, x % 3600 / 60); return std::string(b); };
      printf("training on %zu bytes (%zu held-out), %zu params, batch %d x ctx %d%s\n", data.size(), nval, count_params(cl.cfg), B, T, tk ? (", tokens: " + std::to_string(tk->vocab()) + " symbols").c_str() : "");
      int start = 1;
      if (!ckdir.empty()) {
        std::filesystem::create_directories(ckdir);
        const int s0 = ckpt_load(ckdir + "/ckpt.bin", m);   // throws if a checkpoint exists but does not fit this model: never silently restarts
        if (s0 >= 0) { start = s0 + 1; printf("resumed from the checkpoint at step %d\n", s0); }
      }
      auto t0 = std::chrono::steady_clock::now(); std::vector<int> s(T + 1);
      const int dp_groups = std::max(1, (int)optd("--dp-groups", 1));   // the canonical order of data-parallel training with this many groups (see dtrain --dp)
      if (dp_groups > B) { fprintf(stderr, "--dp-groups %d needs a batch of at least that many sequences\n", dp_groups); return 1; }
      const int stop_after = (int)optd("--stop-after", 0);   // test hook: stop early WITHOUT a final checkpoint, like a crash
      for (int step = start; step <= steps; step++) {
        if (stop_after > 0 && step > stop_after) break;
        float lr = lr_at(step, const_lr ? 0 : steps, lr0);
        m.zero_grads(); double loss = 0;
        auto batch = tk ? sample_batch_tokens(*tk, data, ntr, T, B, seed, step) : sample_batch(data, ntr, T, B, seed, step);
        loss = m.fwd_bwd_groups(batch, T, dp_groups);
        float gn = m.adam_step(lr);
        const bool last = step == steps;
        if (step % log_every == 0 || step == start || last) {
          double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), rate = (double)(step - start + 1) * B * T / secs;
          printf("step %5d  loss %.3f  gnorm %.2f  lr %.5f  %.0f tok/s  eta %s\n", step, loss / B, gn, lr, rate, hms((double)(steps - step) * B * T / rate).c_str()); fflush(stdout);
        }
        if (val_every > 0 && step % val_every == 0) { printf("eval  step %5d  held-out %.4f bits/byte\n", step, heldout_bpb(val_windows)); fflush(stdout); }
        if (!ckdir.empty() && (step % ckpt_every == 0 || last)) {
          cl.save();   // the model directory then holds the weights of this step; the checkpoint also holds the Adam state
          std::string err = ckpt_save(ckdir + "/ckpt.bin", m, step);
          if (!err.empty()) { fprintf(stderr, "error: checkpoint failed: %s\n", err.c_str()); return 1; }
          std::vector<int> t; if (tk) t = tk->encode(prompt); else for (unsigned char ch : prompt) t.push_back(ch);
          std::mt19937_64 sr(7); std::string out; m.generate(t, tk ? 60 : 160, 0.8f, 40, sr, [&](int b) { if (tk) { if (b == tk->end_of_text()) return false; for (unsigned char ch : tk->token_bytes(b)) out += (ch >= 32 && ch < 127) ? (char)ch : (ch == 10 ? '|' : '.'); return true; } out += (b >= 32 && b < 127) ? (char)b : (b == 10 ? '|' : '.'); return true; });
          printf("checkpoint at step %d (this process has written %.1f GB to disk so far)  sample: %s%s\n", step, disk_written_gb(), prompt.c_str(), out.c_str()); fflush(stdout);
        }
      }
      prof::report();   // only prints when built with -DSWARM_PROF
      printf("val loss %.3f (uniform baseline %.3f)\n", val(), std::log((double)cl.cfg.vocab));
      printf("held-out %d windows: %.4f bits/byte\n", val_windows, heldout_bpb(val_windows));
      cl.save();
      printf("this process wrote %.2f GB to disk in total\n", disk_written_gb());
      return 0;
    }
    const double seed_arg = optd("--seed", -1);   // (sample: --seed S makes the text repeatable)
    std::mt19937_64 rng(seed_arg >= 0 ? (uint64_t)seed_arg : (uint64_t)std::random_device{}());
    if (cmd == "sample") {
      std::string pr = opt("--prompt", "The "); std::vector<int> t; if (tk) t = tk->encode(pr); else for (unsigned char ch : pr) t.push_back(ch);
      fwrite(pr.data(), 1, pr.size(), stdout);
      m.generate(t, (int)optd("--n", 200), (float)optd("--temp", 0.8), 40, rng, [&](int b) { if (!tk) { putchar(b); return true; } if (b == tk->end_of_text()) return false; const std::string s = tk->token_bytes(b); fwrite(s.data(), 1, s.size(), stdout); return true; }); puts("");
      return 0;
    }
    if (cmd == "eval") {   // synczero eval MODEL_DIR --data FILE_OR_DIR [--windows 200]: how well does the model predict text it has not seen? Evenly spaced windows over all of it; bits per byte, whatever the tokenizer
      std::string data = load_corpus(opt("--data", "")); const int T = cl.cfg.ctx, nwin = std::max(1, (int)optd("--windows", 200)); const size_t span = tk ? (size_t)bpe::span_bytes(T) : (size_t)T + 1;
      if (data.size() < 2 * span) { fprintf(stderr, "need --data with at least %zu bytes\n", 2 * span); return 1; }
      std::vector<int> s(T + 1); const size_t room = data.size() - span - 1;
      auto pass = [&](const char* what) { double nats = 0, bytes = 0, toks = 0;
      for (int i = 0; i < nwin; i++) { const size_t st = nwin > 1 ? room * i / (nwin - 1) : 0;
        if (tk) { const size_t cov = bpe::window_tokens(*tk, std::string_view(data).substr(st ? st - 1 : 0, span), st > 0, (size_t)T + 1, s); bytes += (double)(cov - tk->bytes_of[s[0]].size()); }
        else { for (int k = 0; k <= T; k++) s[k] = (unsigned char)data[st + k]; bytes += T; }
        nats += m.fwd_bwd(s.data(), T, 0.f) * T; toks += T; }
      printf("%s%d windows of %d tokens (%.0f bytes of text, %.2f bytes per token): loss %.4f nats per token = %.4f bits per byte (perplexity %.2f per token)\n", what, nwin, T, bytes, bytes / toks, nats / toks, nats / bytes / std::log(2.0), std::exp(nats / toks)); };
      if (has_flag("--compare-int8")) { pass("float32: "); m.enable_int8(); pass("int8:    "); } else pass("");
      return 0;
    }
    if (cmd == "serve") { LocalBackend be(m, cl, tk.get()); Server(be, opt("--name", "synczero-0")).run(opt("--host", "127.0.0.1"), (int)optd("--port", 8080)); return 0; }
  } catch (std::exception& e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
  fprintf(stderr, "unknown command %s\n", cmd.c_str()); return 1;
}
