// Master node: registry + shard placement + self-healing. Holds NO weights.
//  - workers heartbeat in (HELLO + shard inventory) on the control port
//  - every second the reconciler compares reality with the goal "each shard has R fresh
//    copies on R different nodes" and issues INIT / FETCH (peer-to-peer copy) / DROP
//  - a small HTTP admin interface on --http: GET /status, GET /health, POST /admin/replication
// Persistent state (master.txt): config, replication factor R, seed, which shards exist.
// Node membership is rebuilt from heartbeats, so workers can come and go freely.
#pragma once
#include <algorithm>
#include <cstdarg>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <set>
#include <sstream>
#include <unistd.h>
#include <thread>
#include "avail.hpp"
#include "formats.hpp"
#include "backend.hpp"
#include "dashboard.hpp"
#include "json.hpp"
#include "beacon.hpp"
#include "net.hpp"
#include <strings.h>
#include "auth.hpp"
#include "budget.hpp"
#include "accounts.hpp"
#include "geoip.hpp"
#include "crypto.hpp"
#include "data.hpp"
#include "intent.hpp"
#include "metrics.hpp"
#include "numerics.hpp"
#include "shards.hpp"
#include "widen.hpp"
#include "route.hpp"
#include "update.hpp"

namespace swarm {

class Master {
 public:
  struct Node { int proto = 1; std::string name, host; std::map<std::string, double> rtt; std::string ver, place;   // rtt: milliseconds from this node to each peer, as this node measured them
    bool staged = false, rejected = false, probation = false, distrusted = false, has_loc = false, want_data = false; unsigned long long data_hash = 0; size_t data_bytes = 0; double data_full_t = 0; /* data_hash, data_bytes: running sums over `data` (data::inv_hash); want_data: ask this node for its whole chunk list; data_full_t: when it last sent it */ double lat = 0, lon = 0;   // ver: the release this node runs; staged: it holds the owner's newest package; lat, lon, place: where it says it is
              int port = 0; size_t quota = 0, used = 0, pending = 0; double last = -1e9, suspect = 0; int inflight = 0, sessions = 0, threads = 0; bool was_alive = false, elig = true; unsigned long wseq = 0; std::map<std::string, long> shards; std::map<std::string, std::set<long>> sets;   // shards: version of each LIVE disk copy; sets: versions of the snapshot sets (published epochs) it holds, per shard
              size_t ram_quota = 0, ram_weights = 0, ram_kv = 0, ram_wcap = 0, read_bytes = 0, rss = 0, fs_free = 0, fs_total = 0; unsigned cores = 0; double load1 = 0; unsigned long fs_id = 0; long hits = 0, misses = 0, prefetched = 0, evictions = 0, stall_ms = 0; size_t wr24 = 0, wbudget = 0; int api_port = 0; bool always_on = false; std::string numc, pk; double bench = 1, avail = 1; long first_wall = 0; std::map<std::string, size_t> data; size_t data_placed = 0; int trainer = 0; };   // trainer: 0 = no owner key on this node, 1 = it can run the swarm's trainer, 2 = it does; data: the chunks of the corpus it holds (name -> size); data_placed: bytes of chunks sent its way since its last heartbeat  // tiers: reported by heartbeat (api_port: where this node serves the dashboard; pk: its public key; bench: GFLOP/s of one thread; avail: how much of the recent time it was there; first_wall: when it first joined)
  struct Sh { bool created = false; long version = 0; bool zero = false; uint64_t gseed = 0; long ostep = -1; };   // zero: a block grown into the running model (created with zero output projections at `version`, optimizer step `ostep`)
  struct Seg { std::string node, host; int port = 0; std::vector<std::string> shards; };  // one pipeline hop
  struct Session { uint64_t id = 0; std::string allow; /* "A<hex>": the experts this request may use (empty: all) */ std::vector<Seg> route; bool route_ok = false; std::vector<Seg> touched; long epoch = -1, version = -1; int moves = 0; };   // epoch: the model version its route computes with (-1: the live model); version: the same as a number (the live model's version too); moves: how often it was moved to another version  // touched: every node that may hold KV for it       // one generation: its route holds its KV caches

  explicit Master(const std::string& dir) : dir_(dir) { load(); load_tokenizer(); started_ = now(); if (const char* e = getenv("SYNCZERO_TEST_AVAIL_TAU_S")) avail_tau_s_ = std::max(2.0, atof(e)); }
  // owner_pk_hex: the public key of the swarm's owner (see auth.hpp); "" = an open swarm that has no owner (anyone who can reach it may train, push, administer).
  static void create(const std::string& dir, const Config& c, int R, uint64_t seed, const std::string& owner_pk_hex = "", const std::string& tokenizer_text = "") {
    std::filesystem::create_directories(dir);
    Master m; m.dir_ = dir; m.cfg = c; m.R = R; m.seed = seed; m.swarm_id_ = net::random_id(); m.owner_pk_ = owner_pk_hex;
    if (!tokenizer_text.empty()) { std::ofstream(dir + "/tokenizer.bpe.tmp", std::ios::binary) << tokenizer_text; os::rename(dir + "/tokenizer.bpe.tmp", dir + "/tokenizer.bpe"); }   // (not part of master.txt: that is sent to every node whenever it changes)
    for (auto& s : shard_names(c)) m.sh[s];
    m.save();
  }
  Config cfg;
  // The swarm's tokenizer (src/bpe.hpp), or none: then the model is byte-level. A file next to master.txt (every node keeps a copy, fetched from the leader: a node that becomes leader has it);
  // fixed for the life of the swarm - the model's vocabulary is its size.
  void load_tokenizer() { tok_.reset(); std::ifstream f(dir_ + "/tokenizer.bpe", std::ios::binary); std::string txt((std::istreambuf_iterator<char>(f)), {}); auto t = std::make_shared<bpe::Tokenizer>(); if (f && bpe::Tokenizer::parse(txt, *t)) tok_ = t; }
  const bpe::Tokenizer* tokenizer() const { return tok_.get(); }
  // ---- software updates (src/update.hpp, docs/DESIGN.md "Updates") ----------------------------------------------------------------------------------------------------------------------------
  // The owner puts a signed release into the swarm (POST /admin/update: the manifest line, a newline, the package); nodes fetch it (GET /update) and install it when it is their turn: ONE node at a
  // time, and the node that hosts this leader last (its restart means a new election). mu_ is held by the callers.
  bool grant_update(const std::string& name) {
    if (upd_.empty()) return false; auto it = nodes.find(name); if (it == nodes.end()) return false; const Node& n = it->second;
    if (n.ver.empty() || !n.staged || !update::version_newer(upd_.version, n.ver)) return false;   // nothing to do, or not ready (the package is not on the node yet)
    for (auto& [nm, o] : nodes) if (alive(o) && o.rejected) { if (upd_paused_ != upd_.sha512) { upd_paused_ = upd_.sha512; log("update to %s is PAUSED: node %s rolled it back (the new program did not work there); nobody else installs it", upd_.version.c_str(), net::disp(nm).c_str()); } return false; }
    // WAVES: how many nodes may be installing the release at once. The first node goes alone; every node that has proved itself (it runs the release and has left its probation) lets one more node in, so the waves
    // double (1, 1, 2, 4, 8, ...), capped at a share of the swarm (SYNCZERO_UPDATE_WAVE_FRAC, default 10%). Always-on nodes - the reliable ones - go first: until three nodes are confirmed, a node that is not
    // always-on waits while an always-on node is still behind (a bad release shows up there, not on a volunteer's laptop). A rollback anywhere pauses everything (above), as before.
    const double t = now(); int confirmed = 0, inflight = 0, total = 0, behind_always = 0;
    for (auto& [nm, o] : nodes) {
      if (!alive(o) || o.ver.empty()) continue; total++;
      if (!update::version_newer(upd_.version, o.ver)) { if (!o.probation) confirmed++; else if (nm != name) inflight++; }   // runs the release: confirmed, or still on probation
      else if (nm != name) { auto g = upd_inflight_.find(nm); if (g != upd_inflight_.end() && t - g->second < 150) inflight++; else if (o.staged && o.always_on) behind_always++; }   // granted a moment ago: on its way
    }
    const bool mine = upd_inflight_.count(name) && t - upd_inflight_[name] < 150;   // (already granted: stays granted while it installs)
    { const char* e = getenv("SYNCZERO_UPDATE_WAVE_FRAC"); const double frac = e ? std::max(0.0, atof(e)) : 0.10; const int cap = std::max(1, (int)std::ceil(frac * total)); const int limit = std::min(cap, std::max(1, confirmed));
      if (!mine && inflight >= limit) { if (upd_waiting_ != std::to_string(inflight) + "/" + std::to_string(limit) + upd_.sha512) { upd_waiting_ = std::to_string(inflight) + "/" + std::to_string(limit) + upd_.sha512; log("update to %s: %d node(s) are installing or on probation, the wave allows %d (%d confirmed of %d): the next node waits", upd_.version.c_str(), inflight, limit, confirmed, total); } return false; }
      if (!mine && confirmed < 3 && !n.always_on && behind_always > 0) return false; }   // (the reliable nodes first)
    if (!numerics_.empty() && upd_.numerics != numerics_) return false;                           // another arithmetic class: only the owner may decide that (the nodes hold back too)
    if (name == host_node_) {   // the leader's node goes last: after the others that CAN update (they hold the package) - a node that opted out, or that has failed three times, is not waited for - and not in the first 30 s
      if (t - std::max(upd_since_, started_) < 30) return false;
      for (auto& [nm, o] : nodes) if (nm != name && alive(o) && o.staged && !o.ver.empty() && update::version_newer(upd_.version, o.ver) && upd_grants_[nm] < 3) return false; }
    if (upd_grant_ != name) { upd_grant_ = name; upd_grants_[name]++; log("update to %s: it is the turn of node %s", upd_.version.c_str(), net::disp(name).c_str()); }
    upd_grant_t_ = t; upd_inflight_[name] = t; return true;
  }
  Json update_json() const {
    if (upd_.empty()) return Json();
    int cur = 0, total = 0; Json behind = Json::array(), paused = Json::array(); for (auto& [nm, n] : nodes) if (alive(n) && n.rejected) paused.push(net::disp(nm));
    for (auto& [nm, n] : nodes) { if (!alive(n) || n.ver.empty()) continue; total++; if (!update::version_newer(upd_.version, n.ver)) cur++; else behind.push(net::disp(nm)); }
    return Json::object().set("version", upd_.version).set("platform", upd_.platform).set("numerics", upd_.numerics).set("size", upd_.size).set("nodes_current", cur).set("nodes_total", total).set("behind", behind)
        .set("held_back", !numerics_.empty() && upd_.numerics != numerics_).set("paused_by", paused);
  }
  Json rtt_json(const Node& n) const { Json o = Json::object(); for (auto& [peer, ms] : n.rtt) { auto it = nodes.find(peer); if (it != nodes.end() && alive(it->second)) o.set(net::disp(peer), std::round(ms * 100) / 100); } return o; }   // (to the peers that are alive)
  std::string update_package() const { std::ifstream f(dir_ + "/update.pkg", std::ios::binary); return std::string((std::istreambuf_iterator<char>(f)), {}); }
  Json admin_update(const std::string& body, int& code) {
    auto fail = [&](int c, const std::string& m) { code = c; return Json::object().set("ok", false).set("message", m); };
    const size_t nl = body.find('\n'); update::Manifest m;
    if (nl == std::string::npos || !update::Manifest::parse_line(body.substr(0, nl), m)) return fail(400, "expected the manifest line (update VERSION PLATFORM NUMERICS SIZE SHA512 SIGNATURE), a newline and the package");
    const std::string pkg = body.substr(nl + 1);
    { std::lock_guard<std::mutex> lk(mu_); if (owner_pk_.empty()) return fail(400, "a swarm without an owner key cannot take updates (nobody could sign them)"); if (!m.verify(owner_pk_)) return fail(403, "the manifest is not signed by this swarm's owner key"); }
    if (!m.matches(pkg)) return fail(400, "the package is not the one the manifest names (size or SHA-512 differ)");
    { std::ofstream o(dir_ + "/update.pkg.tmp", std::ios::binary); o << pkg; if (!o) return fail(500, "cannot write the package"); } os::rename(dir_ + "/update.pkg.tmp", dir_ + "/update.pkg");
    std::string note; { std::lock_guard<std::mutex> lk(mu_); upd_ = m; upd_grant_.clear(); upd_grants_.clear(); upd_inflight_.clear(); upd_since_ = now(); dirty_ = true; log("update: release %s (%s, arithmetic %s, %.1f MB) is in the swarm; the nodes install it in waves (1, 1, 2, 4, ...)", m.version.c_str(), m.platform.c_str(), m.numerics.c_str(), pkg.size() / 1e6);
      if (!numerics_.empty() && m.numerics != numerics_) note = "its arithmetic class (" + m.numerics + ") is not the swarm's (" + numerics_ + "): the nodes will NOT install it by themselves"; }
    return Json::object().set("ok", true).set("version", m.version).set("message", note.empty() ? "in the swarm: the nodes install it one at a time, the node that hosts the leader last" : note);
  }
  std::string tokenizer_file() const { return tok_ ? tok_->serialize() : std::string(); }
  Json tokenizer_json() const { return tok_ ? Json::object().set("hash", tok_->hash()).set("vocab", tok_->vocab()) : Json(); }

  void set_info(const std::string& host, int http_port) { host_ = host; http_port_ = http_port; }
  // Leadership: a master is the leader of one TERM. Every command it sends carries the term; workers refuse commands of an older term, and a
  // master that hears of a newer term steps down (the process ends). The elected master is started by a worker with --term (see Worker).
  void set_term(unsigned long t) { term_ = t; }
  unsigned long term() const { return term_; }
  const std::string& swarm_id() const { return swarm_id_; }
  const std::string& owner_pk() const { return owner_pk_; }
  std::set<std::string> trainer_pks() { std::lock_guard<std::mutex> lk(mu_); std::set<std::string> s; for (auto& kv : trainers_) s.insert(kv.second); return s; }   // the keys that may sign a training run's calls
  void set_host_node(const std::string& id) { host_node_ = id; }   // requests from this machine to a master that a node runs are that node's operator's
  auth::NonceCache& nonces() { return nonces_; }
  void set_announce_file(const std::string& f) { announce_file_ = f; }   // where to write "<control port> <http port>" once listening (a worker that started us reads it)
  void run(const std::string& host, int port) {
    port_ = port; if (host_.empty()) host_ = host; started_ = now();
    std::thread([this] { long last = st_prefills.load() + st_decodes.load(); for (;;) { std::this_thread::sleep_for(std::chrono::seconds(1)); long cur = st_prefills.load() + st_decodes.load();
      { std::lock_guard<std::mutex> lk(tpmu_); tput_.push_back((double)(cur - last)); while (tput_.size() > 120) tput_.pop_front(); } last = cur; } }).detach();
    int cf = net::listen_on(host, port);
    if (cf < 0) { perror("master listen"); exit(1); }
    port_ = net::bound_port(cf);   // port 0 = the OS picked one
    printf("[master] control %s:%d  term %lu  R=%d  shards=%zu  params=%zu\n", host.c_str(), port_, term_, R, sh.size(), count_params(cfg));
    { // tell the operator exactly what to type on a new machine
      const bool any = host.empty() || host == "0.0.0.0"; std::string adv = any ? net::local_address_towards("8.8.8.8", 53) : host; if (adv.empty()) adv = any ? "<this machine's address>" : host;
      printf("[master] dashboard: http://%s:%d/ui\n[master] to add a worker (any machine that can reach %s:%d):   synczero worker --master %s:%d --disk 8G --ram 1G --threads 2\n", adv.c_str(), http_port_, adv.c_str(), port_, adv.c_str(), port_);
      if (host == "127.0.0.1") printf("[master] this master listens on 127.0.0.1 only; start it with --host 0.0.0.0 to accept workers from other machines\n");
      fflush(stdout); }
    { const bool any = host.empty() || host == "0.0.0.0"; std::string adv = any ? net::local_address_towards("8.8.8.8", 53) : host; if (adv.empty()) adv = "127.0.0.1"; if (!advertise_.empty()) adv = advertise_; ctl_adv_ = http_adv_ = adv; }   // (advertise_: what the node that runs this leader told the swarm about itself - its public address, behind a router)
    { std::lock_guard<std::mutex> lk(mu_); save(); }   // records this term; the state version (seq) moves on
    if (!announce_file_.empty()) { std::ofstream(announce_file_ + ".tmp") << port_ << ' ' << http_port_ << "\n"; os::rename(announce_file_ + ".tmp", announce_file_); }
    std::thread([this] { beacon::announce([this] { return beacon::Info{swarm_id_, ctl_adv_, http_adv_, port_, http_port_, term_}; }, [] { return true; }); }).detach();
    accept_loop(cf, [this](int fd) { handle_ctl(fd); });
    for (;;) { std::this_thread::sleep_for(std::chrono::seconds(1)); try { pass(); } catch (std::exception& e) { fprintf(stderr, "[master] pass error: %s\n", e.what()); } }
  }

 private:
  Master() = default;
  std::string dir_, host_; int R = 2, port_ = 0, http_port_ = 0; uint64_t seed = 1; double started_ = 0;
  std::string owner_pk_;   // hex public key of the swarm's owner; "" = open swarm. Part of the replicated state: every node can check the owner's signatures.
  std::string advertise_;
  std::string swarm_id_, ctl_adv_, http_adv_, announce_file_, state_blob_; unsigned long term_ = 0, seq_ = 0; bool quorum_ = true;
  std::map<std::string, Node> nodes; std::map<std::string, Sh> sh; std::mutex mu_; bool dirty_ = false;
  // ---- the corpus: data shards (src/data.hpp, docs/DESIGN.md "The corpus lives in the swarm") ----
  std::shared_ptr<bpe::Tokenizer> tok_;
  std::vector<std::string> sources_;   // where the corpus came from: one JSON line per source (dataset, revision, license, which bytes of the corpus), see data_source()
  std::vector<data::Shard> data_; std::unordered_map<std::string, size_t> data_size_; long next_data_ = 0; std::map<std::string, double> orphan_seen_;   // data_: the manifest, in corpus order (part of the replicated state); orphan_seen_: chunks nobody asked for, and since when
  struct DataStats { size_t shards = 0, bytes = 0, under = 0, lost = 0, orphans = 0, groups = 0, parity_bytes = 0, rebuilding = 0; int min_copies = 0; } dstats_, ds_acc_;   // dstats_: the corpus figures of the last complete cycle through the manifest; ds_acc_: the cycle that is under way
  size_t corpus_cursor_ = 0; double orphan_scan_t_ = 0; size_t orphans_count_ = 0;   // the repair pass looks at a SLICE of the manifest at a time (docs/DESIGN.md, "Scale-out control plane")
  static size_t corpus_slice() { static const size_t v = [] { const char* e = getenv("SYNCZERO_CORPUS_SLICE"); const long x = e ? atol(e) : 0; return x > 0 ? (size_t)x : (size_t)50000; }(); return v; }
  std::unordered_map<std::string, std::vector<std::pair<Node*, size_t>>> chunk_index_;   // chunk -> the nodes that hold it (any state) and the size they hold: kept up to date by nd_set / nd_del, never rebuilt
  // Erasure coding of the corpus (src/erasure.hpp, docs/DESIGN.md "Surviving churn"): K chunks and the M parity chunks made from them are a GROUP; each of the K + M blocks is stored ONCE, on different nodes, and
  // any K of them give all of them back. Parity chunks are chunks (named like them, from the same counter) but are not part of the corpus: they are not in `data_`, the trainer never reads them.
  struct Group { int k = 0, m = 0; size_t len = 0; std::vector<std::string> names; };   // names: K data chunks, then M parity chunks; len: the length every block is padded to (the longest data chunk)
  std::atomic<unsigned long> inv_hellos_{0}, inv_fulls_{0};   // heartbeats received / of them with the node's whole chunk list (status: data.heartbeats, data.full_lists)
  std::set<std::string> proto_seen_;   // (node:protocol) pairs that have been logged
  std::vector<std::string> unknown_;   // lines of master.txt that this program does not know (from a newer release of the same format): written back as they were
  std::map<std::string, std::string> placed_;   // chunk name -> the node data_place chose for it, until the commit
  std::vector<Group> groups_; std::unordered_map<std::string, size_t> group_of_; std::map<std::string, data::Shard> parity_; std::map<std::string, double> lost_seen_;
  double rebuild_grace_s() const { const char* e = getenv("SYNCZERO_REBUILD_GRACE_S"); return e ? atof(e) : 120.0; }   // a block whose only copy is on a node that is away is rebuilt only after this long (a node that comes back costs nothing)
  void index_groups() { group_of_.clear(); for (size_t i = 0; i < groups_.size(); i++) for (auto& n : groups_[i].names) group_of_[n] = i; }
  static double orphan_grace_s() { static const double v = [] { const char* e = getenv("SYNCZERO_DATA_ORPHAN_S"); const double x = e ? atof(e) : 0; return x > 0 ? x : 600.0; }(); return v; }
  // ---- continuous batching state (see infer_step_batched) ----
  struct BReq { Session* s; const std::vector<int>* win; int pos; std::vector<float>* logits; std::mutex m; std::condition_variable cv; bool done = false, ok = false;
                BReq(Session* s_, const std::vector<int>* w, int p, std::vector<float>* l) : s(s_), win(w), pos(p), logits(l) {} };
  static constexpr size_t kMaxBatch = 32; static constexpr int kBatchWindowUs = 1500; static constexpr long kBatchMinHopUs = 600;   // batching only pays when a hop costs real compute
  std::mutex bmu_; std::condition_variable bcv_; std::deque<BReq*> bq_; bool bthread_ = false;
  std::atomic<int> active_{0}; std::atomic<bool> batching_{false};   // opt-in (--batch): measured slower with the model in RAM, neutral when disk-bound
   std::atomic<long> st_batches{0}, st_batched_rows{0};
  std::atomic<long> single_hop_us_{0};   // EWMA of worker compute per hop for a lone session (decides whether batching pays)
  // ---- request log (what the model is doing right now / just did) ----
  struct ReqInfo { uint64_t id = 0; double start = 0, end = 0; int prompt_tokens = 0, new_tokens = 0; std::string error; long version = -1; int moves = 0; };   // version: the model version it was computed with (moves: how often it was moved to a newer one)
  std::mutex rmu_; std::map<uint64_t, ReqInfo> active_reqs_; std::deque<ReqInfo> recent_reqs_;
  // ---- training progress, reported by `synczero dtrain` after every step ----
  struct TrainInfo { bool active = false; std::string trainer; int step = 0, steps = 0; double loss = 0, gnorm = 0, lr = 0, tok_s = 0, updated = 0; std::deque<double> hist; };
  std::mutex trmu_; TrainInfo train_;
  // ---- tokens/s history (one sample per second, so the dashboard has a curve from its very first paint) ----
  std::mutex tpmu_; std::deque<double> tput_;
  // Totals since the swarm was made (docs/DESIGN.md, "What the status shows"): tokens the trainer has used, tokens served. In the replicated state (the line `totals`), so a new leader goes on counting.
  struct Totals { double trained = 0, served_prompt = 0, served_new = 0; long last_step = 0, requests = 0; };
  std::mutex totmu_; Totals totals_; std::deque<std::pair<double, int>> served_hist_; std::atomic<bool> totals_dirty_{false}; double totals_saved_ = 0;   // served_hist_: (time, generated tokens) of the requests of the last five minutes
  void totals_touch() { if (now() - totals_saved_ > 30) { totals_saved_ = now(); totals_dirty_ = true; } }   // (saved with the next pass of the leader, at most every 30 s)
  auth::NonceCache nonces_;
  // ---- identities and budgets (src/budget.hpp, docs/DESIGN.md "Fair use") ----
  std::map<std::string, std::string> trainers_;                 // node id -> public key of a node the owner has allowed to train (replicated state; see auth.hpp)
  std::map<std::string, std::string> bound_pk_;                 // node id -> the public key it is bound to (first heartbeat wins; in the replicated state: nobody can take over an ID)
  std::map<std::string, std::pair<long, double>> known_;        // node id -> (first seen, availability) from the replicated state, so a new leader does not forget how long nodes have been around
  static constexpr double kWebEarnPerHour = 100000;   // a browser account earns at most this many tokens per hour (junk and farming limit)
  std::map<std::string, std::pair<double, double>> web_earn_;
  bool lan_free_ = false, owner_free_ = false;   // a request from a private network (the owner's phone on the home network) is not limited, like the operator on the leader's machine: `ctl budget lan-free off` makes it a browser like any other
  AccountBook accounts_; bool accounts_loaded_ = false; double accounts_saved_ = 0;   // the token accounts (src/accounts.hpp)
  BudgetPolicy policy_; Ledger ledger_; Rates rates_; double peak_ = 0, rates_t_ = 0, save_t_ = 0; std::string host_node_; update::Manifest upd_; double avail_tau_s_ = 259200, avail_t_ = 0; std::string upd_grant_, upd_paused_, upd_waiting_; std::map<std::string, double> upd_inflight_; double upd_grant_t_ = 0, upd_since_ = 0; std::map<std::string, int> upd_grants_;   // upd_: the release the owner has put into the swarm; upd_grant_: the node that is installing it now
  // host_node_: the node whose child process this master is ("" = a dedicated master)
  auth::LeaseCache leases_; std::mutex tokmu_; std::unordered_map<std::string, long> tok_ok_;   // verified node tokens (a signature check costs ~2 ms)
  std::atomic<bool> maintenance_{false};   // model out of service while its weights are being replaced
  // Serving while training (docs/DESIGN.md, "Training and serving at the same time"): a trainer that keeps its working state in the workers' RAM leaves the
  // disk copies alone and publishes snapshot sets; the model is then served at an EPOCH = a version every shard can be read at (live copy or set).
  std::atomic<int> repairs_pending_{0};   // shards the reconciler would copy or drop if training did not hold it back (the trainer opens a repair window when there are some)
  bool rep_auto_ = true; int rep_auto_max_ = 100, rep_now_ = 0;   // automatic replication (see reconcile): on, up to this many nodes; the number of copies wanted at the last pass
  static bool helpers_on() { static const bool on = getenv("SYNCZERO_NO_HELPERS") == nullptr; return on; }
  // THE INT8 QUALITY GATE (docs/DAYNIGHT.md): with the gate on, an int8 copy is served only for a version whose int8 copy was measured against its float32 original and approved (synczero int8 gate); until one is, the last approved one - or float32 - answers.
  // THE NODE LEDGER (docs/ZERO-CONFIG.md, "Every node has one ID"): what the leader has seen of every node, by its ID, kept across restarts of the node AND of the leader (<dir>/ledger.json): when it first appeared, how often it came
  // back (sessions), how long it was online in all, how much of every hour of the last 7 days, how long a request to its peers takes (a smoothed value and a histogram: <5, <20, <50, <100, <250, <500, <1000 ms, more), and how fast it computes.
  struct NodeStat { long long first = 0, last = 0, session_start = 0; double online_s = 0, lat_ms = 0, speed = 0; long sessions = 0, lat_n = 0; unsigned hist[8] = {0, 0, 0, 0, 0, 0, 0, 0}; long long hour_id[168]; float hour_s[168]; NodeStat() { for (int i = 0; i < 168; i++) { hour_id[i] = -1; hour_s[i] = 0; } } };
  std::map<std::string, NodeStat> nledger_; bool ledger_dirty_ = false, ledger_loaded_ = false; double ledger_saved_ = 0;
  static int lat_bucket(double ms) { static const double lim[7] = {5, 20, 50, 100, 250, 500, 1000}; for (int i = 0; i < 7; i++) if (ms < lim[i]) return i; return 7; }
  void ledger_note(const std::string& nm, const Node& n, bool a, double dt) {   // (mu_ held; once per pass of the leader's loop)
    const long long wall = unix_s(); NodeStat& L = nledger_[nm]; if (L.first == 0) { L.first = wall; ledger_dirty_ = true; }
    if (a && L.session_start == 0) { L.session_start = wall; L.sessions++; ledger_dirty_ = true; } else if (!a && L.session_start != 0) { L.session_start = 0; ledger_dirty_ = true; }
    if (a) { L.last = wall; L.online_s += dt; const long long h = wall / 3600; const int k = (int)(h % 168); if (L.hour_id[k] != h) { L.hour_id[k] = h; L.hour_s[k] = 0; } L.hour_s[k] += (float)dt; L.speed += (n.bench - L.speed) * std::min(1.0, dt / 120.0);
      std::vector<double> v; for (auto& [peer, ms] : n.rtt) { auto it = nodes.find(peer); if (it != nodes.end() && alive(it->second) && ms > 0) v.push_back(ms); }
      if (!v.empty()) { std::sort(v.begin(), v.end()); const double med = v[v.size() / 2]; L.lat_ms = L.lat_n == 0 ? med : L.lat_ms + (med - L.lat_ms) * std::min(1.0, dt / 60.0); L.lat_n++; L.hist[lat_bucket(med)]++; }
      ledger_dirty_ = true; }
  }
  double ledger_avail(const NodeStat& L, int hours) const {   // the share of the last `hours` hours (but no more than the node has existed) it was online
    const long long wall = unix_s(), cur = wall / 3600; double on = 0; for (int i = 0; i < 168; i++) if (L.hour_id[i] >= 0 && L.hour_id[i] > cur - hours && L.hour_id[i] <= cur) on += L.hour_s[i];
    const double span = std::min((double)hours * 3600.0, std::max(60.0, (double)(wall - L.first))); return std::min(1.0, on / span);
  }
  double ledger_p95(const NodeStat& L) const { unsigned tot = 0; for (unsigned c : L.hist) tot += c; if (!tot) return 0; static const double up[8] = {5, 20, 50, 100, 250, 500, 1000, 2000}; unsigned acc = 0; for (int i = 0; i < 8; i++) { acc += L.hist[i]; if (acc >= 0.95 * tot) return up[i]; } return up[7]; }
  Json ledger_json(const std::string& nm, const NodeStat& L) const {
    Json h = Json::array(); for (unsigned c : L.hist) h.push((double)c);
    return Json::object().set("id", nm).set("label", net::disp(nm)).set("first_seen", (double)L.first).set("last_seen", (double)L.last).set("sessions", (double)L.sessions).set("online_s", L.online_s).set("session_s", L.session_start ? (double)(unix_s() - L.session_start) : 0.0)
      .set("availability_24h", std::round(ledger_avail(L, 24) * 10000) / 10000).set("availability_7d", std::round(ledger_avail(L, 168) * 10000) / 10000).set("rtt_ms", std::round(L.lat_ms * 10) / 10).set("rtt_p95_ms", ledger_p95(L)).set("rtt_histogram", h).set("speed", std::round(L.speed * 10) / 10);
  }
  Json ledger_node_json(const std::string& nm) const { auto it = nledger_.find(nm); if (it == nledger_.end()) return Json::object(); const NodeStat& L = it->second; return Json::object().set("first_seen", (double)L.first).set("sessions", (double)L.sessions).set("session_s", L.session_start ? (double)(unix_s() - L.session_start) : 0.0).set("availability_24h", std::round(ledger_avail(L, 24) * 10000) / 10000).set("availability_7d", std::round(ledger_avail(L, 168) * 10000) / 10000).set("rtt_ms", std::round(L.lat_ms * 10) / 10).set("rtt_p95_ms", ledger_p95(L)); }
  Json ledger_all() { std::lock_guard<std::mutex> lk(mu_); Json a = Json::array(); for (auto& [nm, L] : nledger_) { Json j = ledger_json(nm, L); auto it = nodes.find(nm); j.set("state", it != nodes.end() && alive(it->second) ? "alive" : "offline"); a.push(j); } return Json::object().set("nodes", a).set("at", (double)unix_s()); }
  void ledger_save() {   // (mu_ held) every minute when something changed: atomically, so a crash never leaves half a file
    if (!ledger_dirty_ || now() - ledger_saved_ < 60) return; ledger_saved_ = now(); ledger_dirty_ = false; const long long wall = unix_s(); Json o = Json::object();
    for (auto it = nledger_.begin(); it != nledger_.end();) { if (it->second.last > 0 && wall - it->second.last > 90LL * 86400) { it = nledger_.erase(it); continue; } const NodeStat& L = it->second; Json hs = Json::array(); for (int i = 0; i < 168; i++) if (L.hour_id[i] >= 0) hs.push(Json::array().push((double)L.hour_id[i]).push((double)L.hour_s[i]));
      Json h = Json::array(); for (unsigned c : L.hist) h.push((double)c);
      o.set(it->first, Json::object().set("first", (double)L.first).set("last", (double)L.last).set("online_s", L.online_s).set("lat_ms", L.lat_ms).set("speed", L.speed).set("sessions", (double)L.sessions).set("lat_n", (double)L.lat_n).set("hist", h).set("hours", hs)); ++it; }
    const std::string tmp = dir_ + "/ledger.json.tmp"; { std::ofstream f(tmp); f << o.dump(); } os::rename(tmp, dir_ + "/ledger.json");
  }
  void ledger_load() {
    std::ifstream f(dir_ + "/ledger.json"); if (!f) return; std::string txt((std::istreambuf_iterator<char>(f)), {}); Json o; try { o = Json::parse(txt); } catch (std::exception&) { return; }
    for (auto& [id, j] : o.o) { NodeStat L; L.first = (long long)j.get("first").num(); L.last = (long long)j.get("last").num(); L.online_s = j.get("online_s").num(); L.lat_ms = j.get("lat_ms").num(); L.speed = j.get("speed").num(); L.sessions = (long)j.get("sessions").num(); L.lat_n = (long)j.get("lat_n").num();
      for (size_t i = 0; i < 8 && i < j.get("hist").a.size(); i++) L.hist[i] = (unsigned)j.get("hist").a[i].num(); for (auto& e : j.get("hours").a) if (e.a.size() == 2) { const long long hid = (long long)e.a[0].num(); const int k = (int)(hid % 168); L.hour_id[k] = hid; L.hour_s[k] = (float)e.a[1].num(); }
      nledger_[id] = L; }   // (session_start stays 0: whoever is alive again counts as a new session - the leader was not there to see how the old one ended)
  }
  // THE ROLLING CORPUS (docs/ZERO-CONFIG.md, "The corpus stays within its limit"): the corpus may not grow without end. The trainer reports which chunks it samples and how much (`data_used_`); when the corpus is over its limit the OLDEST
  // chunks that the training has used enough - `retire_epochs_` times their size sampled, 2 by default - are taken out of the manifest (the nodes drop their copies after the usual grace); chunks that are not used up yet stay, and the
  // feed waits while the corpus is at its limit. The limit: `ctl corpus limit SIZE|auto|off`; auto = a fifth of the disk the nodes give, divided by the copies.
  std::map<std::string, double> data_used_; double corpus_cap_cfg_ = 0, retire_epochs_ = 2.0, retired_bytes_ = 0, used_saved_ = 0, retire_t_ = 0; long retired_chunks_ = 0; bool used_dirty_ = false, used_loaded_ = false;   // corpus_cap_cfg_: 0 auto, < 0 off, > 0 bytes
  static double parse_bytes(const std::string& t) { if (t.empty()) return 0; char* e = nullptr; const double v = strtod(t.c_str(), &e); double m = 1; if (e && *e) { switch (toupper(*e)) { case 'K': m = 1024.0; break; case 'M': m = 1048576.0; break; case 'G': m = 1073741824.0; break; case 'T': m = 1099511627776.0; break; default: break; } } return v * m; }
  double corpus_total_locked() const { double t = 0; for (auto& d : data_) t += (double)d.size; return t; }
  double corpus_cap_locked() const {   // bytes of text the swarm may hold (0: no limit)
    if (corpus_cap_cfg_ < 0) return 0; if (corpus_cap_cfg_ > 0) return corpus_cap_cfg_;
    double q = 0; bool unlimited = false; for (auto& [nm, n] : nodes) if (alive(n)) { if (n.quota == 0) unlimited = true; q += (double)n.quota; }
    return unlimited || q <= 0 ? 50.0 * 1073741824.0 : 0.2 * q / (double)std::max(1, R);
  }
  void retire_pass_locked() {
    const double cap = corpus_cap_locked(); if (cap <= 0 || data_.empty()) return; double total = corpus_total_locked(); if (total <= cap) return; const double target = 0.9 * cap;
    auto enough = [&](const std::string& n) { auto z = data_size_.find(n); auto u = data_used_.find(n); return z != data_size_.end() && u != data_used_.end() && u->second >= retire_epochs_ * (double)z->second; };
    std::set<std::string> gone; std::set<size_t> gone_groups;
    for (auto& d : data_) {
      if (total <= target) break; if (gone.count(d.name)) continue; auto gi = group_of_.find(d.name);
      if (gi == group_of_.end()) { if (enough(d.name)) { gone.insert(d.name); total -= (double)d.size; } continue; }
      if (gone_groups.count(gi->second)) continue; const Group& g = groups_[gi->second]; bool all = true; for (int i = 0; i < g.k; i++) if (!enough(g.names[i])) all = false;   // (an erasure group goes whole or not at all)
      if (all) { gone_groups.insert(gi->second); for (int i = 0; i < g.k; i++) { gone.insert(g.names[i]); total -= (double)data_size_[g.names[i]]; } }
    }
    if (gone.empty()) return; double bytes = 0; std::vector<data::Shard> keep; for (auto& d : data_) { if (gone.count(d.name)) bytes += (double)d.size; else keep.push_back(d); }
    for (auto& n : gone) { data_size_.erase(n); data_used_.erase(n); lost_seen_.erase(n); }
    if (!gone_groups.empty()) { std::vector<Group> ng; for (size_t i = 0; i < groups_.size(); i++) { if (gone_groups.count(i)) { for (size_t k = (size_t)groups_[i].k; k < groups_[i].names.size(); k++) { parity_.erase(groups_[i].names[k]); lost_seen_.erase(groups_[i].names[k]); } } else ng.push_back(groups_[i]); } groups_ = ng; }
    data_ = keep; index_groups(); retired_bytes_ += bytes; retired_chunks_ += (long)gone.size(); used_dirty_ = true; dirty_ = true;
    log("corpus: %zu chunk(s), %.1f MB, retired - the oldest ones the training has used (%.1f times their size) - to stay within the limit of %.1f MB; %zu chunks left", gone.size(), bytes / 1048576.0, retire_epochs_, cap / 1048576.0, data_.size());
  }
  void used_load_save_locked() {
    if (!used_loaded_) { used_loaded_ = true; std::ifstream f(dir_ + "/data-used.json"); if (f) { std::string txt((std::istreambuf_iterator<char>(f)), {}); try { Json o = Json::parse(txt); for (auto& [n, v] : o.get("used").o) data_used_[n] = v.num(); retired_bytes_ = o.get("retired_bytes").num(); retired_chunks_ = (long)o.get("retired_chunks").num(); } catch (std::exception&) {} } }
    if (used_dirty_ && now() - used_saved_ > 60) { used_saved_ = now(); used_dirty_ = false; Json u = Json::object(); for (auto& [n, v] : data_used_) if (data_size_.count(n)) u.set(n, std::round(v)); const std::string tmp = dir_ + "/data-used.json.tmp"; { std::ofstream f(tmp); f << Json::object().set("used", u).set("retired_bytes", retired_bytes_).set("retired_chunks", (double)retired_chunks_).dump(); } os::rename(tmp, dir_ + "/data-used.json"); }
  }
  Json corpus_json_locked() const {
    double used = 0; for (auto& d : data_) { auto u = data_used_.find(d.name); if (u != data_used_.end()) used += u->second; } const double tot = corpus_total_locked();
    return Json::object().set("cap_bytes", corpus_cap_locked()).set("cap_setting", corpus_cap_cfg_ < 0 ? "off" : corpus_cap_cfg_ == 0 ? "auto" : "set").set("retire_epochs", retire_epochs_).set("retired_chunks", (double)retired_chunks_).set("retired_bytes", retired_bytes_).set("used_epochs", tot > 0 ? std::round(used / tot * 1000) / 1000 : 0.0);
  }
  Json set_corpus(const Json& b) {   // POST /admin/corpus {"cap":"20G"|"auto"|"off", "epochs": 2}
    std::lock_guard<std::mutex> lk(mu_);
    if (b.get("cap").t == Json::Str) { const std::string c = b.get("cap").s; corpus_cap_cfg_ = c == "off" ? -1 : c == "auto" ? 0 : std::max(1.0, parse_bytes(c)); dirty_ = true; }
    if (!b.get("epochs").is_null()) { retire_epochs_ = std::max(0.0, b.get("epochs").num()); dirty_ = true; }
    if (b.get("now").b) retire_pass_locked();
    return corpus_json_locked().set("ok", true);
  }
  struct PartInfo { long long at = 0; long updates = 0; double tokens = 0; }; std::map<std::string, PartInfo> part_info_;   // per part (an expert "e3", "router", "base"): when it was last trained, how many updates and tokens so far - each expert has its own version
  int serve_experts_m_ = 0; std::map<int, std::vector<float>> tok_table_;   // GATEWAY: with serve_experts_m_ > 0 a request is answered with the experts its prompt needs most (from the profile's token table), the others are not asked
  std::string expertmap_; Json expert_summary_;   // what each expert is expert in (synczero experts profile --post): the whole map (which chunks go to which expert) and a short summary for the status
  bool gate_on_ = false; std::set<long> gate_ok_; struct GateRes { long version = -1; bool ok = false; double f32 = 0, q8 = 0, gap = 0; long long at = 0; } gate_res_;
  long long f_ver_ = -1, f_at_ = 0, q_ver_ = -1, q_at_ = 0; long best_f_ = -1, best_q_ = -1; std::map<long long, long long> vt_f_, vt_q_;   // step -> the time (seconds since 1970) that version was first seen: the VERSION NUMBER people see is that time
    // the float32 model's published version and the int8 copy's, each with the time (seconds since 1970, 64 bits: a plain long is 32 bits on Windows) it first appeared here
  std::atomic<bool> training_{false}; std::atomic<double> training_beat_{0}; long epoch_ = -1; bool int8_ = true; bool cool_ = true; std::atomic<bool> cooling_{false}; double cool_t_ = 0, cool_note_t_ = 0; double q8_behind_since_ = 0; /* int8_: serve from the int8 copies when every shard has one (the owner: `ctl serve int8 on|off`) */ std::string numerics_; std::string trainer_id_; bool intent_on_ = true; std::string intent_args_; double last_req_t_ = 0;   // trainer_id_: who holds the training mode; intent_*: the swarm trains by itself - ON unless the owner turns it off (replicated state); last_req_t_: when a request last started or ended   // epoch_ (under mu_): the version new sessions are served at while training_
  std::atomic<long> st_rpcs{0}, st_hop_us{0}, st_worker_us{0}, st_prefills{0}, st_decodes{0}, st_recoveries{0}, st_busy{0};  // pipeline latency stats

  static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
  void nd_set(Node& n, const std::string& nm, size_t sz) {   // every change of a node's chunk table goes through nd_set / nd_del / nd_clear: the node's running sum and the leader's index of holders stay right
    auto it = n.data.find(nm); auto& iv = chunk_index_[nm];
    if (it != n.data.end()) { n.data_hash -= data::inv_hash(nm, it->second); n.data_bytes -= it->second; it->second = sz; for (auto& e : iv) if (e.first == &n) { e.second = sz; break; } }
    else { n.data[nm] = sz; iv.push_back({&n, sz}); }
    n.data_hash += data::inv_hash(nm, sz); n.data_bytes += sz; }
  void index_drop(Node& n, const std::string& nm) { auto ci = chunk_index_.find(nm); if (ci == chunk_index_.end()) return; auto& iv = ci->second; for (size_t k = 0; k < iv.size(); k++) if (iv[k].first == &n) { iv[k] = iv.back(); iv.pop_back(); break; } if (iv.empty()) chunk_index_.erase(ci); }
  void nd_del(Node& n, const std::string& nm) { auto it = n.data.find(nm); if (it == n.data.end()) return; n.data_hash -= data::inv_hash(nm, it->second); n.data_bytes -= it->second; n.data.erase(it); index_drop(n, nm); }
  void nd_clear(Node& n) { for (auto& [nm, sz] : n.data) index_drop(n, nm); n.data.clear(); n.data_hash = 0; n.data_bytes = 0; }
  static bool alive(const Node& n) { return now() - n.last < 4.0 && !n.distrusted; }   // (a node that an audit caught giving wrong answers does not count: nothing is placed on it, no route uses it)
  static constexpr double kTrainerFreshS = 45;   // a trainer that has not reported (every few seconds, also while a step is running) for this long is gone
  static int trainer_silence_s() { static const int v = [] { const char* e = getenv("SYNCZERO_TRAINER_SILENCE_S"); const int x = e ? atoi(e) : 0; return x > 0 ? x : 600; }(); return v; }   // training mode ends by itself when the trainer has not reported for this long (a test can shorten it)
  net::Reply rpcm(const std::string& host, int port, const std::string& line, const std::string* payload = nullptr, int connect_ms = 1000, int io_ms = 20000) {
    return net::rpc(host, port, "@" + std::to_string(term_) + " " + line, payload, connect_ms, io_ms);   // "@term" lets a worker refuse a deposed leader
  }
  template <class F> static void accept_loop(int lfd, F f) {
    std::thread([lfd, f] { for (;;) { int c = accept(lfd, nullptr, nullptr); if (c >= 0) std::thread([f, c] { try { f(c); } catch (std::exception& e) { fprintf(stderr, "[master] %s\n", e.what()); } }).detach(); } }).detach();
  }
  __attribute__((format(printf, 1, 2))) static void log(const char* fmt, ...) { va_list ap; va_start(ap, fmt); printf("[master] "); vprintf(fmt, ap); printf("\n"); fflush(stdout); va_end(ap); }

  void save() {
    std::string tmp = dir_ + "/master.txt.tmp"; seq_++;   // every save is a new version of the replicated state
    { std::ofstream f(tmp);
      f << "format " << formats::state_write_format(cfg.arch, cfg.moe()) << "\n";   // the first line: which format this file is in (a program that reads an older format migrates, one that reads a newer one does not lead it)
      f << "config " << cfg.vocab << ' ' << cfg.d << ' ' << cfg.layers << ' ' << cfg.heads << ' ' << cfg.ctx << ' ' << ffs(cfg) << "\nreplication " << R << "\nrepauto " << (rep_auto_ ? 1 : 0) << ' ' << rep_auto_max_ << "\nseed " << seed << "\nint8 " << (int8_ ? 1 : 0) << "\ncool " << (cool_ ? 1 : 0) << "\n";
      f << "swarm_id " << swarm_id_ << "\nterm " << term_ << "\nseq " << seq_ << "\nhttp_port " << http_port_ << "\n"; if (!owner_pk_.empty()) f << "owner " << owner_pk_ << "\n";
      for (auto& [id, n] : nodes) if (now() - n.last < 600) f << "peer " << id << ' ' << n.host << ' ' << n.port << ' ' << (n.elig ? 1 : 0) << ' ' << n.first_wall << ' ' << n.avail << "\n";   // who to ask after a restart (and how long it has been around)
      for (auto& d : distrust_) f << "distrust " << d << "\n";   // nodes an audit caught giving wrong answers
      for (auto& [id, pk] : bound_pk_) f << "bind " << id << ' ' << pk << "\n";   // which key speaks for which node
      if (!numerics_.empty()) f << "numerics " << numerics_ << "\n";
      for (auto& [id, pk] : trainers_) f << "trainer " << id << ' ' << pk << "\n";   // which nodes may train (the owner allowed them)
      f << "budget2 " << policy_.line() << "\n"; f << "int8every " << (long)int8_every_s_ << "\n"; f << "int8gate " << (gate_on_ ? "on" : "off") << "\n"; f << "owner_free " << (owner_free_ ? 1 : 0) << "\n"; f << "lan_free " << (lan_free_ ? 1 : 0) << "\n"; f << "serve_experts " << serve_experts_m_ << "\n"; f << "corpus_cap " << corpus_cap_cfg_ << ' ' << retire_epochs_ << "\n"; for (auto& [pn, pi] : part_info_) f << "partver " << pn << ' ' << pi.at << ' ' << pi.updates << ' ' << pi.tokens << "\n"; for (long v : gate_ok_) f << "gateok " << v << "\n"; f << "gateres " << gate_res_.version << ' ' << (gate_res_.ok ? 1 : 0) << ' ' << gate_res_.f32 << ' ' << gate_res_.q8 << ' ' << gate_res_.gap << ' ' << gate_res_.at << "\n"; f << "vstamp " << f_ver_ << ' ' << f_at_ << ' ' << q_ver_ << ' ' << q_at_ << "\n"; for (auto& kv : vt_f_) f << "vt f " << kv.first << ' ' << kv.second << "\n"; for (auto& kv : vt_q_) f << "vt q " << kv.first << ' ' << kv.second << "\n"; f << "train_intent " << (intent_on_ ? "on" : "off") << (intent_args_.empty() ? "" : " " + intent_args_) << "\n";
      { std::lock_guard<std::mutex> lt(totmu_); f << "totals " << (long long)totals_.trained << ' ' << totals_.last_step << ' ' << (long long)totals_.served_prompt << ' ' << (long long)totals_.served_new << ' ' << totals_.requests << "\n"; }
      f << "next_data " << next_data_ << "\n"; for (auto& d : data_) f << "data " << d.name << ' ' << d.size << ' ' << d.hash << "\n";
      for (auto& [pn, pd] : parity_) f << "parity " << pn << ' ' << pd.size << ' ' << pd.hash << "\n";
      for (auto& g : groups_) { f << "group " << g.k << ' ' << g.m << ' ' << g.len; for (auto& n : g.names) f << ' ' << n; f << "\n"; }
      for (auto& s : sources_) f << "dsource " << s << "\n";
      if (!upd_.empty()) f << upd_.line() << "\n";   // the release the owner put into the swarm (the package itself is the file update.pkg next to this one)
      for (auto& [n, s] : sh) f << "shard " << n << ' ' << s.created << ' ' << s.version << "\n";
      for (auto& u : unknown_) f << u << "\n";
      for (auto& [n, s] : sh) if (s.zero) f << "grown " << n << ' ' << s.gseed << ' ' << s.ostep << "\n"; }
    os::rename(tmp, dir_ + "/master.txt");
    { std::ifstream f(dir_ + "/master.txt"); state_blob_.assign(std::istreambuf_iterator<char>(f), {}); }   // what followers replicate
  }
  void load() {
    std::ifstream f0(dir_ + "/master.txt"); if (!f0) throw std::runtime_error("no master.txt in " + dir_ + " (run cluster-init)");
    std::string line; unknown_.clear();   // (read line by line: a line this program does not know is kept and written back, so that an older leader does not lose what a newer one added)
    while (std::getline(f0, line)) {
      std::istringstream f(line); std::string k; if (!(f >> k)) continue;
      if (k == "format") { int n = 0; f >> n; if (n > formats::kState()) throw std::runtime_error("the swarm's state is in format " + std::to_string(n) + ", written by a newer synczero; this program reads format " + std::to_string(formats::kState()) + " at most and must not lead it (it would lose what it does not understand): update this node"); continue; }
      if (k == "config") f >> cfg.vocab >> cfg.d >> cfg.layers >> cfg.heads >> cfg.ctx >> FfTok{cfg};
      else if (k == "replication") f >> R; else if (k == "repauto") { int a = 1, m = 100; f >> a >> m; rep_auto_ = a != 0; if (m >= 2) rep_auto_max_ = m; } else if (k == "seed") f >> seed; else if (k == "int8") { int v = 1; f >> v; int8_ = v != 0; } else if (k == "cool") { int v = 1; f >> v; cool_ = v != 0; } else if (k == "name") { std::string ignored; f >> ignored; }   // (older states had a swarm name: there is only one swarm)
      else if (k == "owner") f >> owner_pk_; else if (k == "swarm_id") f >> swarm_id_; else if (k == "term") f >> term_; else if (k == "seq") f >> seq_; else if (k == "http_port") f >> http_port_;
      else if (k == "peer") { std::string a, b; int c, d; f >> a >> b >> c >> d; std::string rest; std::getline(f, rest); std::istringstream rs(rest); long fw = 0; double av = 1; if (rs >> fw >> av) known_[a] = {fw, av}; }
      else if (k == "bind") { std::string a, b; f >> a >> b; bound_pk_[a] = b; }
      else if (k == "numerics") f >> numerics_;
      else if (k == "trainer") { std::string a, b; f >> a >> b; if (!a.empty() && b.size() == 64) trainers_[a] = b; }
      else if (k == "next_data") f >> next_data_;
      else if (k == "distrust") { std::string d; f >> d; if (!d.empty()) distrust_.insert(d); }
      else if (k == "parity") { data::Shard d; f >> d.name >> d.size >> d.hash; if (data::valid_name(d.name) && d.size > 0) parity_[d.name] = d; }
      else if (k == "group") { Group g; f >> g.k >> g.m >> g.len; bool good = g.k >= 1 && g.m >= 1 && g.k + g.m <= 255 && g.len > 0; for (int i = 0; good && i < g.k + g.m; i++) { std::string n; f >> n; if (!data::valid_name(n)) good = false; g.names.push_back(n); } if (good) { groups_.push_back(g); index_groups(); } }
      else if (k == "data") { data::Shard d; f >> d.name >> d.size >> d.hash; if (data::valid_name(d.name) && d.size > 0) data_.push_back(d); }
      else if (k == "totals") { long long a = 0, c = 0, d = 0; f >> a >> totals_.last_step >> c >> d >> totals_.requests; totals_.trained = (double)a; totals_.served_prompt = (double)c; totals_.served_new = (double)d; }
      else if (k == "update") { std::string rest; std::getline(f, rest); update::Manifest::parse_line("update" + rest, upd_); }
      else if (k == "dsource") { std::string rest; std::getline(f, rest); const size_t a = rest.find_first_not_of(' '); if (a != std::string::npos && rest.size() - a < 16384) sources_.push_back(rest.substr(a)); }
      else if (k == "budget") { std::string ignored; std::getline(f, ignored); }   // (the policy of older states had a guest share: ignored, the default applies)
      else if (k == "serve_experts") { f >> serve_experts_m_; }
      else if (k == "corpus_cap") { f >> corpus_cap_cfg_ >> retire_epochs_; }
      else if (k == "partver") { std::string pn; PartInfo pi; f >> pn >> pi.at >> pi.updates >> pi.tokens; if (!pn.empty()) part_info_[pn] = pi; }
      else if (k == "lan_free") { int v = 0; f >> v; lan_free_ = v != 0; } else if (k == "owner_free") { int v = 0; f >> v; owner_free_ = v != 0; }
      else if (k == "int8every") { long v = 21600; f >> v; if (v >= 60) int8_every_s_ = (double)v; } else if (k == "int8gate") { std::string w; f >> w; gate_on_ = w == "on"; }
      else if (k == "gateok") { long v = -1; f >> v; if (v >= 0) gate_ok_.insert(v); }
      else if (k == "gateres") { int ok = 0; f >> gate_res_.version >> ok >> gate_res_.f32 >> gate_res_.q8 >> gate_res_.gap >> gate_res_.at; gate_res_.ok = ok != 0; }
      else if (k == "vstamp") { f >> f_ver_ >> f_at_ >> q_ver_ >> q_at_; if (f_ver_ >= 0) vt_f_[f_ver_] = f_at_; if (q_ver_ >= 0) vt_q_[q_ver_] = q_at_; }
      else if (k == "vt") { std::string w; long long a = 0, b = 0; f >> w >> a >> b; (w == "f" ? vt_f_ : vt_q_)[a] = b; }
      else if (k == "train_intent") { std::string st, rest; f >> st; std::getline(f, rest); std::string why; rest = intent::normalize(rest); intent_on_ = st != "off"; intent_args_ = intent::valid(rest, why) ? rest : ""; }
      else if (k == "budget2") { std::string rest; std::getline(f, rest); BudgetPolicy q; if (q.parse(rest)) { q.clamp(); policy_ = q; } }
      else if (k == "grown") { std::string n; uint64_t gs = 0; long os = -1; f >> n >> gs >> os; Sh& g = sh[n]; g.zero = true; g.gseed = gs; g.ostep = os; }
      else if (k == "shard") { std::string n; f >> n; Sh s; f >> s.created >> s.version; sh[n] = s; }
      else unknown_.push_back(line);
    }
    if (swarm_id_.empty()) swarm_id_ = net::random_id();
    for (auto& d : data_) data_size_[d.name] = d.size;
    std::ifstream g(dir_ + "/master.txt"); state_blob_.assign(std::istreambuf_iterator<char>(g), {});
  }

  void handle_ctl(int fd) {
    net::Conn c(fd); net::set_timeout(fd, 3000); if (!net::accept_secure(c)) return;   // (a node from another machine must come through the secure channel)
    for (int n = 0; n < 1000000; n++) { bool got = false; handle_ctl_one(c, got); if (!got) break; }   // (a node keeps its connection from one heartbeat to the next: a pooled connection of net::rpc)
  }
  void handle_ctl_one(net::Conn& c, bool& got) {
    std::string line, payload; if (!net::recv_msg(c, line, payload)) return; got = true;
    std::istringstream is(line); std::string cmd, name, host; int port = 0; size_t quota = 0, used = 0, ramq = 0, ramw = 0, ramkv = 0, rdb = 0, rss = 0, wcap = 0, fsfree = 0, fstotal = 0; unsigned cores = 0; long load100 = 0; unsigned long fsid = 0, wterm = 0, wseq = 0; int welig = 1; size_t wr24 = 0, wbud = 0; long hits = 0, miss = 0, pf = 0, ev = 0, stall = 0; int thr = 0, apiport = 0; std::string pk, numc; long bench10 = 10; int trn = 0, ao = 0;
    std::string ver, loc; int stg = 0, proto = 0;   // proto: the protocol the node speaks (0: a node from before it was said: 1)
    is >> cmd >> name >> host >> port >> quota >> used >> ramq >> ramw >> ramkv >> hits >> miss >> pf >> ev >> rdb >> stall >> thr >> rss >> wcap >> cores >> load100 >> fsfree >> fstotal >> fsid >> wterm >> wseq >> welig >> wr24 >> wbud >> apiport >> pk >> bench10 >> trn >> ao >> numc >> ver >> stg >> loc >> proto;
    if (cmd == "DEPOSE") {   // DEPOSE <term>: a node has been elected leader of a newer term
      if (strtoul(name.c_str(), nullptr, 10) > term_) { log("deposed by the leader of term %s: stepping down", name.c_str()); net::send_msg(c, "OK"); fflush(stdout); _exit(3); }
      net::send_msg(c, "OK ignored"); return;
    }
    if (cmd != "HELLO") { net::send_msg(c, "ERR unknown command"); return; }
    if (proto == 0) proto = 1;
    if (proto < formats::kMinProto()) { net::send_msg(c, "ERR proto: this leader speaks protocol " + std::to_string(formats::kProto()) + " and no node older than " + std::to_string(formats::kMinProto()) + "; this node speaks " + std::to_string(proto) + ": update it"); return; }
    { std::lock_guard<std::mutex> lk(mu_); if (cfg.moe() && proto < 2) { net::send_msg(c, "ERR proto: this swarm's model is a mixture of experts, which needs protocol 2 (release 0.7 or newer); this node speaks " + std::to_string(proto) + ": update it"); return; } }
    if (proto != formats::kProto()) { std::lock_guard<std::mutex> lk(mu_); if (proto_seen_.insert(name + ":" + std::to_string(proto)).second) log("node %s speaks protocol %d, this leader %d (a rolling update: both are understood)", net::disp(name).c_str(), proto, formats::kProto()); }
    if (wterm > term_) {   // a worker follows a leader of a newer term: this master has been replaced
      log("a newer leader exists (term %lu, mine is %lu): stepping down", wterm, term_);
      net::send_msg(c, "ERR stale-leader " + std::to_string(wterm)); fflush(stdout); _exit(3);
    }
    { std::lock_guard<std::mutex> lk(mu_);
      if (!c.peer.empty() && !pk.empty() && c.peer != pk) { net::send_msg(c, "ERR identity: the key this node reports (" + pk.substr(0, 16) + "...) is not the key of the secure channel it speaks through (" + c.peer.substr(0, 16) + "...)"); return; }   // (a HELLO over the secure channel can only come from the node that owns the key)
      auto ex = nodes.find(name);   // a name is an identity: refuse a second live node claiming it from a different address
      if (ex != nodes.end() && alive(ex->second) && (ex->second.host != host || ex->second.port != port)) {
        std::string who = ex->second.host + ":" + std::to_string(ex->second.port);
        static double last = 0; if (now() - last > 10) { log("refused node '%s' at %s:%d: name already in use by live node at %s", net::disp(name).c_str(), host.c_str(), port, who.c_str()); last = now(); }
        net::send_msg(c, "ERR name '" + name + "' is already in use by the live node at " + who); return;
      }
      if (!pk.empty()) {   // a node ID is spoken for by ONE key: the first heartbeat binds it, anyone else claiming that ID is refused
        auto b = bound_pk_.find(name);
        if (b != bound_pk_.end() && b->second != pk) { static double lw = 0; if (now() - lw > 10) { log("refused a node claiming the identity '%s' with another key (an owner can reset it: ctl unbind)", net::disp(name).c_str()); lw = now(); } net::send_msg(c, "ERR identity: node '" + name + "' is bound to another key"); return; }
        if (b == bound_pk_.end()) { bound_pk_[name] = pk; dirty_ = true; }
      }
      if (!numc.empty()) {   // the swarm computes with ONE class of build (numerics.hpp): the first node's class is the swarm's, a node of another class would make replicas differ (mu_ is held)
        bool kept = false; for (auto& [on, o] : nodes) if (on != name && alive(o) && o.numc == numerics_) kept = true;   // is the swarm's class still computed by a node that is alive?
        // (adopting a new class: not in the first seconds of a leader - its view of the nodes is still being built, and a stray node must not decide the class)
        if (numerics_.empty() || (numerics_ != numc && !kept && now() - started_ > 15.0)) { if (!numerics_.empty()) log("every node of class %s is gone: the swarm now computes with builds of class %s (a swarm that was stopped and started with another build)", numerics_.c_str(), numc.c_str()); else log("the swarm computes with builds of class %s", numc.c_str()); numerics_ = numc; dirty_ = true; }
        else if (numerics_ != numc) { static double lw = 0; if (now() - lw > 10) { log("refused a node whose build computes differently (%s, the swarm's is %s)", numc.c_str(), numerics_.c_str()); lw = now(); }
          net::send_msg(c, "ERR numerics: this swarm computes with arithmetic version " + numerics_ + " and this node's build computes " + numc + ": its results would differ in the last bits. Use the same release of synczero as the other nodes (synczero version says which one a build is)"); return; }
      }
      Node& n = nodes[name]; n.proto = proto; n.name = name; n.pk = pk; n.numc = numc; n.ver = ver; n.staged = stg == 1; n.rejected = stg == 2; n.probation = stg == 3; n.distrusted = distrust_.count(name) > 0; { double la = 0, lo = 0; char nm[100] = ""; const int got = sscanf(loc.c_str(), "%lf,%lf,%99s", &la, &lo, nm); n.has_loc = got >= 2 && la >= -90 && la <= 90 && lo >= -180 && lo <= 180; if (n.has_loc) { n.lat = la; n.lon = lo; n.place = got >= 3 && strcmp(nm, "-") != 0 ? nm : ""; } else { n.lat = n.lon = 0; n.place.clear(); } } n.bench = std::max(0.1, bench10 / 10.0); if (n.first_wall == 0) { auto kn = known_.find(name); if (kn != known_.end()) { n.first_wall = kn->second.first; n.avail = kn->second.second; } else n.first_wall = auth::unix_now(); } n.host = host; n.port = port; n.quota = quota; n.used = used; n.last = now(); n.elig = welig != 0; n.wseq = wseq; n.wr24 = wr24; n.wbudget = wbud; n.api_port = apiport; n.trainer = trn; n.always_on = ao != 0; n.shards.clear(); n.sets.clear(); n.data_placed = 0;
      n.ram_quota = ramq; n.ram_weights = ramw; n.ram_kv = ramkv; n.hits = hits; n.misses = miss; n.prefetched = pf; n.evictions = ev; n.read_bytes = rdb; n.stall_ms = stall; n.threads = thr; n.rss = rss; n.ram_wcap = wcap; n.cores = cores; n.load1 = load100 / 100.0; n.fs_free = fsfree; n.fs_total = fstotal; n.fs_id = fsid;
      std::istringstream ps(payload); std::string s; long v; long long adv_hash = -1, adv_count = -1; bool got_full = false;
      while (ps >> s >> v) {
        if (s == "datainv") { adv_hash = v; continue; }   // the node's chunk inventory as one number, and how many chunks: the whole list only comes when the leader asked for it
        if (s == "datacount") { adv_count = v; continue; }
        if (s == "datafull") { got_full = true; nd_clear(n); continue; }   // (the list follows)
        if (s.rfind("rtt/", 0) == 0) { n.rtt[s.substr(4)] = v / 1000.0; continue; }   // "rtt/<peer> <microseconds>": how long a request to that peer took
        if (s.rfind("data/", 0) == 0) { if (got_full && data::valid_name(s.substr(5))) nd_set(n, s.substr(5), (size_t)v); continue; }   // "data/name size": a chunk of the corpus
        if (const auto at = s.find('@'); at != std::string::npos) { n.sets[s.substr(0, at)].insert(v); continue; }   // "shard@version": a published snapshot set, not the live copy
        auto it = sh.find(s); if (it == sh.end()) continue;
        n.shards[s] = v; if (!it->second.created) { it->second.created = true; dirty_ = true; }
        if (v > it->second.version) { it->second.version = v; dirty_ = true; }
      }
      inv_hellos_++; if (got_full) { n.data_full_t = now(); inv_fulls_++; }
      if (adv_count >= 0) {   // does the leader's picture of this node's chunks match the node's own? If not, ask for the list - at most every 10 s (a difference that does not go away must not make the node send 250,000 lines a second)
        const bool same = adv_hash >= 0 && (long long)(n.data_hash & data::kInvMask) == adv_hash && (long long)n.data.size() == adv_count;
        n.want_data = !same && (n.data_full_t == 0 || now() - n.data_full_t >= 10.0); } }
    std::string pl, head;
    { std::lock_guard<std::mutex> lk(mu_);   // the reply tells the worker who leads, who else is in the swarm (for elections) and, if it is behind, the durable state
      head = "OK " + std::to_string(term_) + " " + std::to_string(seq_) + " " + ctl_adv_ + ":" + std::to_string(port_) + " " + http_adv_ + ":" + std::to_string(http_port_) + " " + swarm_id_ + " " + (tok_ ? tok_->hash().substr(0, 16) : "-") + " " + (upd_.empty() ? std::string("-") : upd_.sha512.substr(0, 16)) + " " + (grant_update(name) ? "1" : "0") + " " + (nodes[name].want_data ? "1" : "0");   // (the words after the swarm: the tokenizer's hash, "-" for a byte-level model; the owner's release (hash) and whether it is THIS node's turn to install it) (the last word: the tokenizer's hash, "-" for a byte-level model)
      std::ostringstream o; std::vector<const Node*> v; for (auto& [id, n] : nodes) if (now() - n.last < 600) v.push_back(&n);
      o << "R " << v.size() << "\n"; for (auto* n : v) o << n->name << ' ' << n->host << ' ' << n->port << ' ' << (n->elig ? 1 : 0) << ' ' << (alive(*n) ? 1 : 0) << "\n";
      if (wseq < seq_) o << "S\n" << state_blob_;
      pl = o.str(); }
    net::send_msg(c, head, pl);
  }

  struct Act { std::string kind, shard, target, source; };
  struct DAct { std::string kind, name, target, source; size_t size = 0; std::string hash; };   // DFETCH (copy a chunk of the corpus from `source` to `target`) / DDROP

  // ---- audits (docs/DESIGN.md, "Fair use, version 2: audits"): does a node compute what the swarm computes? ---------------------------------------------------------------------------------------------
  // The arithmetic is the same on every machine (portable numerics), so two honest holders of a shard give the SAME BITS for the same input. Every audit_interval_s() seconds the leader takes the next shard that
  // has two or more holders at the same version, sends all of them one input made from a fixed formula (a RUN on a session of its own), and compares the hashes of the answers. If they differ, the answer of the holders
  // that a trusted node (an always-on node, or one that holds the owner's key) gave, or else the answer of a strict majority, is right; the others are DISTRUSTED: not alive for the swarm any more (their copies are replaced
  // elsewhere, no route uses them), kept in the replicated state until the owner forgives them (`ctl forgive NODE`). Without a trusted node or a majority the holders are only reported (a dispute).
  struct AuditStats { long runs = 0, mismatches = 0, disputes = 0, skipped = 0; std::string last; } audit_; std::set<std::string> distrust_; size_t audit_next_ = 0; double audit_t_ = 0; std::atomic<uint64_t> audit_sid_{0};
  static double audit_interval_s() { const char* e = getenv("SYNCZERO_AUDIT_S"); return e ? std::max(1.0, atof(e)) : 120.0; }
  static bool trusted_node(const Node& n) { return n.always_on || n.trainer > 0; }
  void audit_pass(const Config& c) {
    const double t = now(); if (t - audit_t_ < audit_interval_s()) return;
    struct H { std::string name, host; int port; bool trusted; };
    std::string shard; std::vector<H> hs;
    { std::lock_guard<std::mutex> lk(mu_);
      if (training_ || maintenance_ || !quorum_) return;   // (the live model is changing: replicas are only comparable at rest)
      const auto names = shard_names(c); if (names.empty()) return;
      for (size_t k = 0; k < names.size(); k++) {
        const std::string& s = names[(audit_next_ + k) % names.size()]; std::vector<H> v; long vv = -1; bool same = true;
        for (auto& [nm, n] : nodes) { if (!alive(n)) continue; auto it = n.shards.find(s); if (it == n.shards.end()) continue; if (vv >= 0 && it->second != vv) same = false; vv = it->second; v.push_back({nm, n.host, n.port, trusted_node(n)}); }
        if (v.size() >= 2 && same && sh[s].created && vv == sh[s].version) { shard = s; hs = v; audit_next_ = (audit_next_ + k + 1) % names.size(); break; } }
      if (shard.empty()) return; audit_t_ = t; }
    if (hs.size() > 6) {   // a shard on 600 nodes is not asked of 600: a sample of six, the trusted ones first (the rest of the shards and the next audits come round to the others)
      std::mt19937 rng((unsigned)(t * 1000)); std::shuffle(hs.begin(), hs.end(), rng); std::stable_partition(hs.begin(), hs.end(), [](const H& h) { return h.trusted; }); hs.resize(6); }
    const int n = 4; std::string payload;   // the input: tokens for the embedding, else n x d floats - FRESH RANDOM numbers for every audit (a fixed formula could be recognised and answered by a node that behaves only when audited)
    { std::mt19937_64 rng(std::random_device{}() ^ (uint64_t)(t * 1e6)); std::uniform_real_distribution<float> U(-0.5f, 0.5f);
      if (shard == "emb") { for (int i = 0; i < n; i++) { int32_t tok = (int32_t)(rng() % (uint64_t)std::max(1, c.vocab)); payload.append((const char*)&tok, 4); } }
      else { const int cnt = n * c.d; for (int i = 0; i < cnt; i++) { float f = U(rng); payload.append((const char*)&f, 4); } } }
    std::map<std::string, std::string> hash_of; std::map<std::string, std::vector<std::string>> by_hash; std::vector<std::string> hres(hs.size()); std::vector<size_t> hidx(hs.size()); for (size_t i = 0; i < hidx.size(); i++) hidx[i] = i;
    par_each(hidx, [&](size_t i) {   // (all at once: a holder that does not answer must not hold up the others)
      const H& h = hs[i];
      const uint64_t sid = 0x5A0D170000000000ull | (++audit_sid_);
      const net::Reply r = rpcm(h.host, h.port, "RUN " + std::to_string(sid) + " 0 " + std::to_string(n) + " " + std::to_string(c.vocab) + " " + std::to_string(c.d) + " " + std::to_string(c.layers) + " " + std::to_string(c.heads) + " " + std::to_string(c.ctx) + " " + ffs(c) + " " + shard, &payload, 1000, 30000);
      rpcm(h.host, h.port, "END " + std::to_string(sid), nullptr, 500, 2000);
      if (!r.ok || r.line.rfind("OK", 0) != 0) return;   // (no answer, or an error: not a wrong answer - nothing is judged)
      hres[i] = crypto::sha512_hex(r.payload).substr(0, 32); });
    for (size_t i = 0; i < hs.size(); i++) if (!hres[i].empty()) { hash_of[hs[i].name] = hres[i]; by_hash[hres[i]].push_back(hs[i].name); }
    std::lock_guard<std::mutex> lk(mu_); audit_.runs++;
    if (by_hash.size() < 2) { if (hash_of.size() < 2) audit_.skipped++; audit_.last = "shard " + shard + ": " + std::to_string(hash_of.size()) + " holders answered, " + (by_hash.size() == 1 ? "all the same" : "too few to compare"); return; }
    // who is right?
    std::string ref; int trusted_groups = 0;
    for (auto& [hh, who] : by_hash) { bool tr = false; for (auto& w : who) for (auto& h : hs) if (h.name == w && h.trusted) tr = true; if (tr) { trusted_groups++; ref = hh; } }
    if (trusted_groups > 1) ref.clear();
    else if (trusted_groups == 0) { size_t best = 0, ties = 0; for (auto& [hh, who] : by_hash) { if (who.size() > best) { best = who.size(); ties = 1; ref = hh; } else if (who.size() == best) ties++; } if (ties > 1) ref.clear(); }
    if (ref.empty()) { audit_.disputes++; audit_.last = "shard " + shard + ": the holders disagree and neither a trusted node nor a majority decides (a dispute)"; log("AUDIT of %s: %zu different answers among %zu holders, and no trusted node or majority to say which is right", shard.c_str(), by_hash.size(), hash_of.size()); return; }
    for (auto& [hh, who] : by_hash) if (hh != ref) for (auto& w : who) {
      distrust_.insert(w); auto it = nodes.find(w); if (it != nodes.end()) it->second.distrusted = true; audit_.mismatches++; dirty_ = true;
      audit_.last = "shard " + shard + ": node " + net::disp(w) + " gave another answer than the others - DISTRUSTED";
      log("AUDIT of %s: node %s computed a different answer than %s (trusted or majority): it is DISTRUSTED - nothing is placed on it, no route uses it (the owner can forgive: ctl forgive)", shard.c_str(), net::disp(w).c_str(), by_hash[ref].empty() ? "the others" : net::disp(by_hash[ref][0]).c_str()); }
  }
  // Runs f on every element, up to `maxthreads` at a time (the repair actions of one pass: each waits for a node - up to a second for a connection, minutes for a copy of a shard - and one dead node must not hold up the rest).
  template <class V, class F> static void par_each(V& v, F f, int maxthreads = 0) {
    if (maxthreads <= 0) { const char* e = getenv("SYNCZERO_REPAIR_THREADS"); maxthreads = e ? std::max(1, atoi(e)) : 8; }
    if (v.size() <= 1) { for (auto& x : v) f(x); return; }
    std::atomic<size_t> next{0}; const int nt = (int)std::min<size_t>((size_t)maxthreads, v.size()); std::vector<std::thread> th;
    for (int i = 0; i < nt; i++) th.emplace_back([&] { for (size_t k; (k = next++) < v.size();) f(v[k]); });
    for (auto& t : th) t.join();
  }
  void pass() {
    std::vector<Act> acts; std::vector<DAct> dacts; Config c; uint64_t sd;
    if (training_ && now() - training_beat_.load() > trainer_silence_s()) { training_ = false; log("TRAINING mode off: the trainer has been silent for %d s (the disk copies are the served model again)", trainer_silence_s()); }   // a trainer that died must not leave the swarm in training mode
    { std::lock_guard<std::mutex> lk(mu_); double t = now(); c = cfg; sd = seed;
      const double adt = std::min(30.0, std::max(0.0, t - avail_t_)); avail_t_ = t;   // (seconds since the last pass; a long stall of the leader must not count as an absence of everyone)
      for (auto& [nm, n] : nodes) { bool a = t - n.last < 4.0; if (a != n.was_alive) { log("node %s is now %s", net::disp(nm).c_str(), a ? "ALIVE" : "DEAD"); n.was_alive = a; } n.pending = 0; n.avail += ((a ? 1.0 : 0.0) - n.avail) * std::min(1.0, adt / avail_tau_s_); ledger_note(nm, n, a, adt); }   // availability: a three-day moving average of "was there" in real time (SYNCZERO_TEST_AVAIL_TAU_S shortens it for tests)
      if (!ledger_loaded_) { ledger_loaded_ = true; ledger_load(); } ledger_save(); used_load_save_locked(); if (t - retire_t_ > 30) { retire_t_ = t; retire_pass_locked(); }
      update_epoch_locked();
      std::map<std::string, int> planned; int pending = 0;
      // AUTOMATIC REPLICATION (v0.8.1; `ctl replication auto [MAX]`, on by default, saved with the swarm): while the swarm is small, every node that can hold the WHOLE model comfortably (three times its size - weights and
      // optimizer state - within a quarter of its disk quota) keeps a copy of every shard: copies = the number of such nodes. A computer that is simply started is then a complete copy the trainer can use for data parallelism
      // (`--dp auto`), and one that leaves is not missed. Above MAX such nodes (default 100) the fixed replication factor applies again. Each step ships the update to every replica, so this is for models that are small next to
      // the nodes' disks; SYNCZERO_NO_HELPERS=1 turns it off.
      int helper_target = 0;
      if (rep_auto_ && helpers_on()) { size_t model_b = 0; for (auto& shard : shard_names(c)) model_b += shard_bytes(c, shard);
        int capable = 0; for (auto& [nm, n] : nodes) if (alive(n) && !n.distrusted && (!n.quota || (double)model_b * 3 <= 0.25 * (double)n.quota)) capable++; helper_target = capable <= rep_auto_max_ ? capable : 0; }
      rep_now_ = std::max(R, helper_target);
      auto free_frac = [&](const Node& n) { return n.quota ? ((double)n.quota - n.used - n.pending) / n.quota : 1.0; };
      auto avail_of = [&](const Node* n) { return n->always_on ? std::max(n->avail, 0.99) : n->avail; };   // (a node that says it runs around the clock is trusted to)
      auto avails = [&](const std::vector<Node*>& v) { std::vector<double> a; for (Node* n : v) a.push_back(avail_of(n)); return a; };
      // ALWAYS-ON NODES (docs/DESIGN.md, "Where the whole model lives"): every shard has at least one copy on an always-on node - with ONE such node (the seed) that is the whole model on it - and the
      // rest of its R copies go wherever there is room. A node that says it runs around the clock is trusted to; with none, this changes nothing.
      int nao = 0; for (auto& [nm, n] : nodes) if (alive(n) && n.always_on) nao++;
      const int A = nao > 0 ? 1 : 0;
      for (auto& shard : shard_names(c)) {
        Sh& s = sh[shard]; size_t need = shard_bytes(c, shard);
        std::vector<Node*> fresh, stale;
        for (auto& [nm, n] : nodes) { if (!alive(n)) continue; auto it = n.shards.find(shard); if (it == n.shards.end()) continue; (it->second >= s.version ? fresh : stale).push_back(&n); }
        int ao_fresh = 0; for (Node* n : fresh) if (n->always_on) ao_fresh++;
        auto room = [&](const Node& n) { return !n.quota || (double)n.quota - n.used - n.pending >= (double)need; };
        // The experts of a block (group shards) and its front are used together in every token's route: a copy of one goes, other things being equal, to a node near the holders of the block's other shards (the
        // round trip the nodes measured to each other, `Node::rtt`). Modest: capacity and availability count for more, and a node's own shards of the block are not counted (the groups should spread over nodes).
        std::vector<const Node*> siblings;
        if (c.moe() && c.egroup > 0 && shard.size() > 1 && (shard_is_group(shard) || block_is_front(c, shard))) {
          const int lay = atoi(shard.c_str() + 1);
          for (auto& [nm, n] : nodes) { if (!alive(n)) continue; bool hit = false; for (auto& [sn, v] : n.shards) if (sn != shard && sn.size() > 1 && sn[0] == 'l' && isdigit((unsigned char)sn[1]) && atoi(sn.c_str() + 1) == lay && (shard_is_group(sn) || block_is_front(c, sn))) hit = true; if (hit) siblings.push_back(&n); }
        }
        auto near_bonus = [&](const Node& n) -> double {
          double best = -1; for (const Node* sb : siblings) { if (sb->name == n.name) continue; double ms = -1; auto a = n.rtt.find(sb->name); if (a != n.rtt.end()) ms = a->second; auto b = sb->rtt.find(n.name); if (b != sb->rtt.end()) ms = std::max(ms, b->second); if (ms >= 0 && (best < 0 || ms < best)) best = ms; }   // (the larger of the two directions: a slow node looks fast from its own side)
          return best < 0 ? 0.0 : 0.15 / (1.0 + best);
        };
        auto pick = [&]() -> Node* {
          Node* best = nullptr; double bs = -1e9;
          for (auto& [nm, n] : nodes) {
            if (!alive(n) || n.shards.count(shard)) continue;
            if (!room(n)) continue;
            double score = free_frac(n) - 0.01 * (n.shards.size() + planned[nm]) + 0.2 * avail_of(&n) + near_bonus(n);   // (a copy goes to a node that is there more often, and near its block's other shards)
            if (score > bs) { bs = score; best = &n; }
          }
          return best;
        };
        auto ao_target = [&]() -> Node* {   // an always-on node that should get (or refresh) this shard: one that holds an outdated copy first, else the one with the most room
          Node* best = nullptr; double bs = -1e9;
          for (auto& [nm, n] : nodes) { if (!alive(n) || !n.always_on) continue; auto it = n.shards.find(shard); if (it != n.shards.end() && it->second >= s.version) continue; if (!room(n) && it == n.shards.end()) continue;
            const double score = (it != n.shards.end() ? 1.0 : 0.0) + free_frac(n) - 0.01 * planned[nm]; if (score > bs) { bs = score; best = &n; } }
          return best;
        };
        if (!s.created) { Node* tn = nullptr; if (A) for (auto& [nm, n] : nodes) if (alive(n) && n.always_on && room(n) && (!tn || free_frac(n) > free_frac(*tn))) tn = &n;   // a new shard starts on the seed
                          if (!tn) tn = pick(); if (tn) { acts.push_back({"INIT", shard, tn->name, ""}); tn->pending += need; planned[tn->name]++; } continue; }
        // What would the reconciler do for this shard? (Counted even while training holds it back, so that the trainer can open a repair window: `repairs_pending` in the status.)
        const bool ao_short = !fresh.empty() && ao_fresh < A && ao_target() != nullptr;
        const int Rt = std::max(helper_target, avail::copies_wanted(R, avails(fresh)));   // R, or more when the nodes that hold the copies are not there often enough (src/avail.hpp)
        auto drop_pick = [&]() -> Node* {   // a surplus copy that can go: the rest must stay reachable
          if ((int)fresh.size() <= Rt) return nullptr;
          std::vector<Node*> cand; for (Node* n : fresh) if (!(n->always_on && ao_fresh <= A)) cand.push_back(n); if (cand.empty()) return nullptr;
          Node* w = *std::min_element(cand.begin(), cand.end(), [&](Node* a, Node* b) { return free_frac(*a) < free_frac(*b); });
          const size_t wi = (size_t)(std::find(fresh.begin(), fresh.end(), w) - fresh.begin()); return avail::may_drop(Rt, avails(fresh), wi) ? w : nullptr;
        };
        const bool short_r = !fresh.empty() && (int)fresh.size() < Rt && (!stale.empty() || pick() != nullptr);
        const bool extra = !fresh.empty() && (drop_pick() != nullptr || ((int)fresh.size() >= Rt && !stale.empty()));
        if (ao_short || short_r || extra) pending++;
        if (maintenance_ || training_) continue;   // a weight update (push / training) is running: its writer owns the versions, repairing now would race with it (a FETCH would copy a worker's RAM training state). Repair resumes afterwards - or in a window the trainer opens.
        if (fresh.empty()) continue;  // nothing to copy from (lost, or waiting for a node to return)
        if (ao_short) { Node* tn = ao_target(); acts.push_back({"FETCH", shard, tn->name, fresh[0]->name}); if (!tn->shards.count(shard)) { tn->pending += need; planned[tn->name]++; } }   // the seed gets (or refreshes) its copy first
        else if ((int)fresh.size() < Rt) {
          Node* tn = !stale.empty() ? stale[0] : pick();
          if (tn) { acts.push_back({"FETCH", shard, tn->name, fresh[0]->name}); if (stale.empty()) { tn->pending += need; planned[tn->name]++; } }
        } else if (drop_pick() != nullptr || !stale.empty()) {
          if (Node* w = drop_pick()) acts.push_back({"DROP", shard, w->name, ""});   // one copy too many: from the node with the least room, if the rest are reliable enough - and never the only always-on copy
          else acts.push_back({"DROP", shard, stale[0]->name, ""});
        }
      }
      repairs_pending_ = pending;
      // The corpus: every chunk of the manifest should be on R live nodes. A chunk never changes, so a copy of the right size is a good copy. (Repair does not wait for
      // training: it reads files that training does not touch.)
      { if (corpus_cursor_ >= data_.size()) corpus_cursor_ = 0;
        if (corpus_cursor_ == 0) { ds_acc_ = DataStats(); ds_acc_.shards = data_.size(); ds_acc_.min_copies = data_.empty() ? 0 : 1 << 30; }   // a new cycle through the manifest
        DataStats& ds = ds_acc_; auto in_manifest_has = [&](const std::string& n) { return data_size_.count(n) > 0 || parity_.count(n) > 0; };
        auto holders_of = [&](const std::string& nm, size_t sz) { std::vector<Node*> v; auto it = chunk_index_.find(nm); if (it != chunk_index_.end()) for (auto& [n, s] : it->second) if (s == sz && alive(*n)) v.push_back(n); return v; };   // (the leader's index: no scan of the nodes)
        // A chunk (or parity block) of an erasure group is stored ONCE; the group's blocks must be on different nodes; a block that has no live copy is rebuilt from K others (after a grace period).
        std::map<std::pair<size_t, std::string>, int> gplan;   // (group, node) -> blocks of the group that THIS pass already sends there (two blocks must not be sent to one node, or the next pass moves them again)
        auto grouped_step = [&](const std::string& nm, size_t sz, const std::string& hs) {
          const size_t gi = group_of_.at(nm); const Group& g = groups_[gi]; std::map<std::string, int> mem; int alive_blocks = 0;
          for (auto& bn : g.names) { auto hi = chunk_index_.find(bn); bool any = false; if (hi != chunk_index_.end()) for (auto& [n, s] : hi->second) if (alive(*n)) { mem[n->name]++; any = true; } if (any) alive_blocks++; }
          std::vector<Node*> have = holders_of(nm, sz);
          // Where a block goes: a node that holds no other block of the group; for a REBUILD, when every live node holds one already (a group of 6 blocks and 4 nodes left), the node that holds the fewest - redundancy first,
          // spreading second (the blocks are moved apart again when more nodes are there).
          auto target = [&](bool strict) -> Node* { Node* best = nullptr; int bm = 1 << 30; for (auto& [x, n] : nodes) { if (!alive(n) || n.data.count(nm)) continue; const int mm = mem[x] + gplan[{gi, x}]; if (strict && mm > 0) continue;
              if (n.quota && (double)n.quota - n.used - n.pending < (double)sz) continue; if (!best || mm < bm || (mm == bm && free_frac(n) > free_frac(*best))) { best = &n; bm = mm; } } return best; };
          if (have.empty()) {
            if (alive_blocks < g.k) { ds.lost++; return; }                       // fewer than K blocks alive: nothing to rebuild from (waiting for a node to return)
            ds.rebuilding++; const double first = lost_seen_.emplace(nm, t).first->second;
            if (t - first >= rebuild_grace_s() && dacts.size() < 64) if (Node* tn = target(false)) { dacts.push_back({"DREBUILD", nm, tn->name, "", sz, hs}); tn->pending += sz; planned[tn->name]++; gplan[{gi, tn->name}]++; }
            return; }
          lost_seen_.erase(nm);
          if (have.size() > 1) { Node* w = *std::max_element(have.begin(), have.end(), [&](Node* a, Node* b) { return mem[a->name] != mem[b->name] ? mem[a->name] < mem[b->name] : free_frac(*a) > free_frac(*b); }); if (dacts.size() < 64) dacts.push_back({"DDROP", nm, w->name, "", 0, ""}); }
          else if (mem[have[0]->name] > 1) { ds.under++; if (Node* tn = target(true)) if (dacts.size() < 64) { dacts.push_back({"DFETCH", nm, tn->name, have[0]->name, sz, hs}); tn->pending += sz; planned[tn->name]++; gplan[{gi, tn->name}]++; } }   // two blocks of a group on one node: move one
          ds.min_copies = std::min(ds.min_copies, 1); };
        if (corpus_cursor_ == 0) for (auto& [pn, pd] : parity_) { ds.parity_bytes += pd.size; if (group_of_.count(pn)) grouped_step(pn, pd.size, pd.hash); }   // (the parity blocks: once per cycle)
        const size_t end_i = std::min(data_.size(), corpus_cursor_ + corpus_slice());   // (this pass: the chunks corpus_cursor_ .. end_i - 1)
        for (size_t di = corpus_cursor_; di < end_i; di++) {
          auto& d = data_[di]; ds.bytes += d.size;
          if (group_of_.count(d.name)) { ds.groups = groups_.size(); grouped_step(d.name, d.size, d.hash); continue; }
          std::vector<Node*> have = holders_of(d.name, d.size);
          ds.min_copies = std::min(ds.min_copies, (int)have.size());
          if (have.empty()) { ds.lost++; continue; }   // lost, or waiting for a node to return
          // An always-on node keeps a copy of EVERY chunk, as it keeps every shard of the model (above): the seed can then go on TRAINING alone when it wakes the swarm, not only answer.
          int ao_have = 0; for (Node* n : have) if (n->always_on) ao_have++;
          const std::vector<double> hav = avails(have); const int Rd = avail::copies_wanted(R, hav);   // (as for the shards: more copies where the holders are not there often enough)
          Node* ao_t = nullptr;
          if (A && ao_have < A) for (auto& [nm, n] : nodes) { if (!alive(n) || !n.always_on || n.data.count(d.name)) continue; if (n.quota && (double)n.quota - n.used - n.pending < (double)d.size) continue; if (!ao_t || free_frac(n) > free_frac(*ao_t)) ao_t = &n; }
          if (ao_t) {   // the seed gets its copy first (the copy that is then one too many is dropped from another node, in a later round)
            if ((int)have.size() < R) ds.under++;
            if (dacts.size() < 64) { dacts.push_back({"DFETCH", d.name, ao_t->name, have[0]->name, d.size, d.hash}); ao_t->pending += d.size; planned[ao_t->name]++; }
          } else if ((int)have.size() < Rd) {
            if ((int)have.size() < R) ds.under++; Node* best = nullptr; double bs = -1e9;
            for (auto& [nm, n] : nodes) { if (!alive(n) || n.data.count(d.name)) continue; if (n.quota && (double)n.quota - n.used - n.pending < (double)d.size) continue; const double score = free_frac(n) - 0.001 * planned[nm] + 0.2 * avail_of(&n); if (score > bs) { bs = score; best = &n; } }
            if (best && dacts.size() < 64) { dacts.push_back({"DFETCH", d.name, best->name, have[0]->name, d.size, d.hash}); best->pending += d.size; planned[best->name]++; }
          } else if ((int)have.size() > R && dacts.size() < 64) {
            std::vector<Node*> cand; for (Node* n : have) if (!(n->always_on && ao_have <= A)) cand.push_back(n);   // (never the only always-on copy)
            if (!cand.empty()) { Node* w = *std::min_element(cand.begin(), cand.end(), [&](Node* a, Node* b) { return free_frac(*a) < free_frac(*b); });
              if (avail::may_drop(R, hav, (size_t)(std::find(have.begin(), have.end(), w) - have.begin()))) dacts.push_back({"DDROP", d.name, w->name, "", 0, ""}); }
          }
        }
        corpus_cursor_ = end_i;
        // chunks that are not in the manifest (an ingest that never finished, a corpus that was cleared): the space is freed after a grace period. Looked for every minute (or every grace period), not every pass: it reads
        // every node's table.
        if (t - orphan_scan_t_ >= std::min(30.0, std::max(1.0, orphan_grace_s() / 3))) { orphan_scan_t_ = t;
          std::map<std::string, std::vector<Node*>> orphans; for (auto& [nm, n] : nodes) if (alive(n)) for (auto& [dn, sz] : n.data) if (!in_manifest_has(dn)) orphans[dn].push_back(&n);
          for (auto it = orphan_seen_.begin(); it != orphan_seen_.end();) it = orphans.count(it->first) ? std::next(it) : orphan_seen_.erase(it);
          for (auto& [dn, holders] : orphans) { auto os = orphan_seen_.emplace(dn, t).first; if (t - os->second > orphan_grace_s()) for (Node* n : holders) if (dacts.size() < 64) dacts.push_back({"DDROP", dn, n->name, "", 0, ""}); }
          orphans_count_ = orphans.size(); dstats_.orphans = orphans_count_; }   // (published at once: it does not wait for the end of a cycle through the manifest)
        ds.orphans = orphans_count_;
        if (corpus_cursor_ >= data_.size()) { dstats_ = ds_acc_; corpus_cursor_ = 0; } } }
    { std::lock_guard<std::mutex> lk(mu_); int tot = 0, up = 0; const double t = now();   // a leader that cannot see most of the electable nodes may be cut off from them: it must not repair
      for (auto& [id, n] : nodes) if (n.elig && t - n.last < 600) { tot++; if (t - n.last < 4.0) up++; }
      const bool q = tot < 2 || 2 * up > tot;
      if (q && !quorum_) log("quorum regained (%d of %d electable nodes alive)", up, tot);
      if (!q && quorum_) log("QUORUM LOST (%d of %d electable nodes alive): no repair actions until it is back", up, tot);
      quorum_ = q; }
    if (!quorum_) { acts.clear(); dacts.clear(); }
    par_each(acts, [&](auto& a) {
      Node tn, sn; std::string grown; uint64_t seed_used = sd;
      { std::lock_guard<std::mutex> lk(mu_); tn = nodes[a.target]; if (!a.source.empty()) sn = nodes[a.source];
        const Sh& g = sh[a.shard]; if (a.kind == "INIT" && g.zero) { seed_used = g.gseed; grown = " " + std::to_string(g.version) + " zero " + std::to_string(g.ostep); } }
      net::Reply r;
      if (a.kind == "INIT")
        r = rpcm(tn.host, tn.port, "INIT " + a.shard + " " + std::to_string(seed_used) + " " + std::to_string(c.vocab) + " " + std::to_string(c.d) + " " + std::to_string(c.layers) + " " + std::to_string(c.heads) + " " + std::to_string(c.ctx) + " " + ffs(c) + grown, nullptr, 1000, 60000);
      else if (a.kind == "FETCH") r = rpcm(tn.host, tn.port, "FETCH " + a.shard + " " + sn.host + " " + std::to_string(sn.port), nullptr, 1000, 180000);
      else r = rpcm(tn.host, tn.port, "DROP " + a.shard);
      std::lock_guard<std::mutex> lk(mu_);
      if (!r.ok) { log("%s %s on %s FAILED: %s", a.kind.c_str(), a.shard.c_str(), a.target.c_str(), r.line.c_str()); return; }
      if (a.kind == "DROP") { nodes[a.target].shards.erase(a.shard); log("DROP %s from %s (surplus)", a.shard.c_str(), a.target.c_str()); }
      else { long v = atol(r.line.c_str() + 2); nodes[a.target].shards[a.shard] = v; if (a.kind == "INIT") { sh[a.shard].created = true; sh[a.shard].zero = false; dirty_ = true; }
             log("%s %s -> %s%s%s", a.kind.c_str(), a.shard.c_str(), a.target.c_str(), a.source.empty() ? "" : " from ", a.source.c_str()); }
        });
    par_each(dacts, [&](auto& a) {
      Node tn, sn; { std::lock_guard<std::mutex> lk(mu_); tn = nodes[a.target]; if (!a.source.empty()) sn = nodes[a.source]; }
      std::string rb_payload, rb_line;   // DREBUILD: the group's live blocks and who holds them
      if (a.kind == "DREBUILD") { std::lock_guard<std::mutex> lk(mu_); auto gi = group_of_.find(a.name);
        if (gi != group_of_.end()) { const Group& g = groups_[gi->second]; int idx = 0;
          for (size_t i = 0; i < g.names.size(); i++) { const std::string& bn = g.names[i]; if (bn == a.name) idx = (int)i; size_t bsz = 0; std::string bh;
            if (i < (size_t)g.k) { const auto it = data_size_.find(bn); if (it == data_size_.end()) return; bsz = it->second; for (auto& d : data_) if (d.name == bn) { bh = d.hash; break; } } else { const auto it = parity_.find(bn); if (it == parity_.end()) return; bsz = it->second.size; bh = it->second.hash; }
            std::string hold; for (auto& [x, n] : nodes) if (alive(n)) { auto it = n.data.find(bn); if (it != n.data.end() && it->second == bsz) hold += (hold.empty() ? "" : ",") + n.host + ":" + std::to_string(n.port); }
            if (!hold.empty()) rb_payload += std::to_string(i) + " " + bn + " " + std::to_string(bsz) + " " + bh + " " + hold + "\n"; }
          rb_line = "DREBUILD " + a.name + " " + std::to_string(idx) + " " + std::to_string(g.k) + " " + std::to_string(g.m) + " " + std::to_string(g.len) + " " + std::to_string(a.size) + " " + a.hash; } }
      const net::Reply r = a.kind == "DREBUILD" ? (rb_line.empty() ? net::Reply() : rpcm(tn.host, tn.port, rb_line, &rb_payload, 1000, 300000)) : a.kind == "DFETCH" ? rpcm(tn.host, tn.port, "DFETCH " + a.name + " " + sn.host + " " + std::to_string(sn.port) + " " + std::to_string(a.size) + " " + a.hash, nullptr, 1000, 180000) : rpcm(tn.host, tn.port, "DDROP " + a.name);
      std::lock_guard<std::mutex> lk(mu_);
      if (!r.ok) { log("%s %s on %s FAILED: %s", a.kind.c_str(), a.name.c_str(), net::disp(a.target).c_str(), r.line.c_str()); return; }
      if (a.kind == "DDROP") { nd_del(nodes[a.target], a.name); log("DDROP %s from %s", a.name.c_str(), net::disp(a.target).c_str()); }
      else if (a.kind == "DREBUILD") { nd_set(nodes[a.target], a.name, a.size); lost_seen_.erase(a.name); log("DREBUILD %s on %s (from the other blocks of its group)", a.name.c_str(), net::disp(a.target).c_str()); }
      else { nd_set(nodes[a.target], a.name, a.size); log("DFETCH %s -> %s from %s", a.name.c_str(), net::disp(a.target).c_str(), net::disp(a.source).c_str()); }
        });
    audit_pass(c); auto_cool_tick();
    std::lock_guard<std::mutex> lk(mu_); accounts_tick_locked(); if (now() - save_t_ > 120) { save_t_ = now(); dirty_ = true; }   // (the state is also saved every couple of minutes: it carries how long each node has been around)
    if (totals_dirty_.exchange(false)) dirty_ = true;
    if (dirty_) { save(); dirty_ = false; }
  }
  void accounts_tick_locked() { if (!accounts_loaded_) { accounts_loaded_ = true; accounts_.load(dir_ + "/accounts.json"); } if (accounts_.dirty() && now() - accounts_saved_ > 60) { accounts_saved_ = now(); accounts_.save(dir_ + "/accounts.json"); } }
  // (the older fair-use shares: no longer used to limit anybody)
  void update_budget_locked() {
    const double t = now(); if (t - rates_t_ < 1.0) return; rates_t_ = t;
    std::vector<NodeFacts> v; const long wall = auth::unix_now();
    for (auto& [id, n] : nodes) if (alive(n)) v.push_back({id, (double)std::max(1, n.threads), n.bench, n.avail, (double)(wall - n.first_wall)});
    double m10 = 0; { std::lock_guard<std::mutex> lk(tpmu_); const size_t k = std::min<size_t>(10, tput_.size()); for (size_t i = tput_.size() - k; i < tput_.size(); i++) m10 += tput_[i]; if (k) m10 /= (double)k; }
    if (active_.load() >= 2 && m10 > peak_) peak_ = m10;   // the best throughput seen while the swarm was busy: a lower bound of what it can serve
    peak_ *= 1.0 - 1.0 / 36000;
    rates_ = compute_rates(policy_, v, (double)count_params(cfg), peak_); ledger_.set_rates(rates_, policy_, t);
  }

  // Tie-break between equal replicas. With batching ON, pack sessions onto the same replica (up to 16) so they share
  // weight reads; beyond that, or with batching off, spread them.
  int pack_key(int sessions) const { const int kPack = 16; return !batching_ ? sessions : (sessions < kPack ? kPack - sessions : kPack + sessions); }
  bool fresh_on(const Node& n, const std::string& shard) {
    auto it = n.shards.find(shard); auto s = sh.find(shard);
    return it != n.shards.end() && s != sh.end() && s->second.created && it->second >= s->second.version;
  }
  // ---- epochs: serving a published version of the model while training goes on ----
  // An epoch is a model version. A node can serve shard S at version E if its live disk copy has exactly that version or it holds the snapshot set of it.
  // epoch < 0 means "the live model": the latest version, as before.
  static bool servable_on(const Node& n, const std::string& shard, long e) {
    auto it = n.shards.find(shard); if (it != n.shards.end() && it->second == e) return true;
    auto st = n.sets.find(shard); return st != n.sets.end() && st->second.count(e) > 0;
  }
  bool ok_on(const Node& n, const std::string& shard, long e) {
    if (e < 0) return fresh_on(n, shard);
    auto s = sh.find(shard); return s != sh.end() && s->second.created && servable_on(n, shard, e);
  }
  bool epoch_complete_locked(long e) {   // every shard can be served at version e by some live node
    for (auto& shard : shard_names(cfg)) { bool any = false; for (auto& [nm, n] : nodes) if (alive(n) && ok_on(n, shard, e)) { any = true; break; } if (!any) return false; }
    return true;
  }
  // Which version is served, and in which precision (epoch < 0: the live float model). Float epochs exist while training (the published snapshots); int8 epochs (version | kEpochBit, src/quant.hpp) exist when every shard
  // has an int8 copy of a version on some live node. With int8 on, the newest complete int8 epoch is served as long as it is not older than what could be served in float - or, while training, for q8_grace_s
  // seconds after a newer float version appeared (the nodes quantize a new version within seconds; serving does not flap between the two precisions for that). Not training: only the live version itself.
  static constexpr double q8_grace_s = 60;
  double int8_every_s_ = 21600, int8_snap_at_ = 0, int8_hold_since_ = 0; long int8_served_ = -1;   // the int8 snapshot: how old it may get (owner: ctl int8 every HOURS), when the served one was made, since when training is asked to hold still for the next one
  static long long unix_s() { return (long long)std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count(); }
  void note_versions_locked() {   // a version that is new to this master gets the time (the leader's clock) it was first seen
    const long long fv = best_f_ >= 0 ? best_f_ : (long long)model_version_locked(); if (fv != f_ver_) { f_ver_ = fv; f_at_ = unix_s(); vt_f_[fv] = f_at_; if (vt_f_.size() > 64) vt_f_.erase(vt_f_.begin()); dirty_ = true; }
    if (best_q_ >= 0) { const long long qv = q8::epoch_version(best_q_); if (qv != q_ver_) { q_ver_ = qv; q_at_ = unix_s(); vt_q_[qv] = q_at_; if (vt_q_.size() > 64) vt_q_.erase(vt_q_.begin()); dirty_ = true; } }
  }
  long long stamp_of(const std::map<long long, long long>& m, long v) const { auto it = m.find(v); return it == m.end() ? 0 : it->second; }
  static long node_f32_(const Node& n) { long v = -1; for (auto& kv : n.shards) v = std::max(v, kv.second); return v; }
  static long node_q8_(const Node& n) { long v = -1; for (auto& kv : n.sets) for (long e : kv.second) if (q8::is_epoch(e)) v = std::max(v, q8::epoch_version(e)); return v; }
  bool gate_blocked_locked() const { return gate_on_ && !(gate_res_.version >= 0 && gate_res_.ok); }   // with the quality gate on, int8 serves only while the last measurement approved it (it then covers the snapshots that follow, until the next measurement)
  void update_epoch_locked() {
    long best_f = -1, best_q = -1;
    if (training_) {
      std::set<long> cand; for (auto& [nm, n] : nodes) if (alive(n)) { for (auto& [s, v] : n.shards) cand.insert(v); for (auto& [s, vs] : n.sets) for (long e : vs) if (!q8::is_epoch(e)) cand.insert(e); }
      for (auto it = cand.rbegin(); it != cand.rend(); ++it) if (epoch_complete_locked(*it)) { best_f = *it; break; }
    }
    if (int8_) {
      std::set<long> cq; for (auto& [nm, n] : nodes) if (alive(n)) for (auto& [s, vs] : n.sets) for (long e : vs) if (q8::is_epoch(e)) cq.insert(e);
      for (auto it = cq.rbegin(); it != cq.rend(); ++it) { if (gate_blocked_locked()) continue; if (epoch_complete_locked(*it)) { best_q = *it; break; } }
    }
    best_f_ = best_f; best_q_ = best_q; note_versions_locked();
    long best = best_f;
    if (best_q >= 0) {
      const long live_v = model_version_locked(), vq = q8::epoch_version(best_q);
      if (training_) {   // the int8 copy is a SNAPSHOT of the float32 model, at most int8_every_s_ old: it is always the one that answers while the float32 model trains on
        best = best_q; q8_behind_since_ = 0;
        if (best_q != int8_served_) { int8_served_ = best_q; int8_snap_at_ = now(); if (vq < 100) int8_snap_at_ -= int8_every_s_ - std::min(int8_every_s_, 300.0); int8_hold_since_ = 0; log("the int8 snapshot is version %ld (the float32 model trains on; the next snapshot in %.1f h)", vq, int8_every_s_ / 3600.0); } }
      else if (vq >= live_v) { best = best_q; q8_behind_since_ = 0; }
    } else q8_behind_since_ = 0;
    if (best != epoch_) {
      if (training_ || int8_) {
        if (best >= 0) log("serving the model at version %ld%s (was %s)", q8::is_epoch(best) ? q8::epoch_version(best) : best, q8::is_epoch(best) ? ", int8" : "", epoch_ < 0 ? "the live model" : (std::to_string(q8::is_epoch(epoch_) ? q8::epoch_version(epoch_) : epoch_) + (q8::is_epoch(epoch_) ? " int8" : "")).c_str());
        else if (training_) log("no complete version of the model can be served now (was %ld)", epoch_);
        else log("serving the live model in float32 again (was int8 version %ld)", q8::epoch_version(epoch_)); }
      epoch_ = best; }
  }
  // The epoch for a route that is being planned: a session keeps its own as long as every shard can still be served at it (its KV caches belong to that
  // version), otherwise it moves to the current one (its caches are cold anyway: the step restarts as a full prefill).
  long pick_epoch_locked(long prev) {
    if (prev >= 0 && epoch_complete_locked(prev)) return prev;
    if (training_ || int8_) update_epoch_locked();   // from the views as they are NOW (the once-a-second pass may be stale when snapshots come quickly)
    return epoch_;
  }
  // A worker answered "noepoch <shard> <version>": it no longer holds that version (a snapshot set was deleted, or its live copy moved on). Correct our view of it
  // until its next heartbeat, so the next route avoids it; that is not a failure of the node.
  void forget_epoch(const std::string& node, const std::string& what) {
    std::istringstream ls(what); std::string shard; long e = -1; ls >> shard >> e;
    std::lock_guard<std::mutex> lk(mu_); auto it = nodes.find(node); if (it == nodes.end()) return;
    it->second.sets[shard].erase(e); auto c = it->second.shards.find(shard); if (c != it->second.shards.end() && c->second == e) c->second = -2;
  }
  long model_version_locked() { const auto o = shard_names(cfg); auto it = o.empty() ? sh.end() : sh.find(o[0]); return it == sh.end() ? -1 : it->second.version; }
  // (caller holds mu_) Choose the node for the pipeline step starting at shard index `pos`: a live,
  // non-suspect node holding a FRESH copy (or, for an epoch, a copy of that version), preferring the longest run of consecutive shards
  // (fewest network hops), then the least busy.
  // Round trip time between two nodes in ms, from what either of them measured; -1 if nobody has.
  double rtt_between(const std::string& a, const std::string& b) const {
    if (a.empty() || b.empty() || a == b) return a == b && !a.empty() ? 0 : -1;
    auto ia = nodes.find(a); if (ia != nodes.end()) { auto r = ia->second.rtt.find(b); if (r != ia->second.rtt.end()) return r->second; }
    auto ib = nodes.find(b); if (ib != nodes.end()) { auto r = ib->second.rtt.find(a); if (r != ib->second.rtt.end()) return r->second; }
    return -1;
  }
 public:
  void set_advertise(const std::string& a) { advertise_ = a; }
  // The owner's gate: {"mode":"on"|"off"} or a result {"version":V,"ok":true,"f32_bpb":..,"int8_bpb":..,"gap":..}
  Json set_gate(const Json& b, int& code) {
    std::lock_guard<std::mutex> lk(mu_);
    if (b.get("mode").t == Json::Str) { const bool on = b.get("mode").s == "on"; if (on != gate_on_) { gate_on_ = on; dirty_ = true; update_epoch_locked(); log("int8 quality gate %s", on ? "on: an int8 copy is served only once it has been measured against its float32 original" : "off: every complete int8 copy is served"); } }
    if (!b.get("version").is_null()) {
      if (b.get("version").num() < 0) { code = 400; return Json::object().set("ok", false).set("message", "no version"); }
      gate_res_.version = (long)b.get("version").num(); gate_res_.ok = b.get("ok").b; gate_res_.f32 = b.get("f32_bpb").num(); gate_res_.q8 = b.get("int8_bpb").num(); gate_res_.gap = b.get("gap").num(); gate_res_.at = unix_s();
      if (gate_res_.ok) { gate_ok_.insert(gate_res_.version); while (gate_ok_.size() > 8) gate_ok_.erase(gate_ok_.begin()); }
      dirty_ = true; update_epoch_locked();
      log("int8 gate: version %ld %s (float32 %.4f, int8 %.4f bits per byte, %+.2f%%)", gate_res_.version, gate_res_.ok ? "APPROVED for serving" : "REJECTED: the int8 copy is too much worse than its float32 original", gate_res_.f32, gate_res_.q8, 100.0 * gate_res_.gap);
    }
    Json a = Json::array(); for (long v : gate_ok_) a.push((double)v);
    return Json::object().set("ok", true).set("on", gate_on_).set("approved", a);
  }
  Json set_expertmap(const std::string& body, int& code) {
    if (body.size() > (8u << 20)) { code = 413; return Json::object().set("ok", false).set("message", "the expert map is larger than 8 MB"); }
    Json j; try { j = Json::parse(body); } catch (std::exception& e) { code = 400; return Json::object().set("ok", false).set("message", e.what()); }
    if (j.get("experts").a.empty()) { code = 400; return Json::object().set("ok", false).set("message", "no experts in the map"); }
    std::lock_guard<std::mutex> lk(mu_); expertmap_ = body; load_tok_table_locked(j); expert_summary_ = Json::object().set("at", (double)unix_s()).set("version", j.get("version").num()).set("balance", j.get("balance").num()).set("experts", j.get("experts")).set("chunks", (double)j.get("chunks").o.size());
    { std::ofstream f(dir_ + "/expertmap.json.tmp"); f << body; } os::rename(dir_ + "/expertmap.json.tmp", dir_ + "/expertmap.json"); log("EXPERT MAP: %zu experts, %zu chunks assigned (balance %.2f)", j.get("experts").a.size(), j.get("chunks").o.size(), j.get("balance").num());
    return Json::object().set("ok", true).set("experts", (double)j.get("experts").a.size()).set("chunks", (double)j.get("chunks").o.size());
  }
  void load_tok_table_locked(const Json& j) { tok_table_.clear(); for (auto& kv : j.get("tokens").o) { std::vector<float> v; for (auto& x : kv.second.a) v.push_back((float)x.num()); if (!v.empty()) tok_table_[atoi(kv.first.c_str())] = std::move(v); } }
  // The experts a prompt needs: the profile says, for the commonest tokens, how each token's slots spread over the experts; the prompt's tokens add them up and the m highest are allowed ("A<hex>", one bit per expert). Empty: all experts.
  std::string allow_for(const std::vector<int>& toks) {
    std::lock_guard<std::mutex> lk(mu_); const int E = cfg.experts, K = cfg.topk; if (serve_experts_m_ <= 0 || !cfg.moe() || tok_table_.empty() || serve_experts_m_ >= E) return "";
    std::vector<double> sc(E, 0.0); int seen = 0; for (int t : toks) { auto it = tok_table_.find(t); if (it == tok_table_.end() || (int)it->second.size() != E) continue; seen++; for (int e = 0; e < E; e++) sc[e] += it->second[e]; }
    if (seen == 0) return ""; const int m = std::max(K, std::min(serve_experts_m_, E)); std::vector<int> ord(E); for (int e = 0; e < E; e++) ord[e] = e; std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return sc[a] > sc[b]; });
    std::vector<unsigned char> bits((size_t)(E + 7) / 8, 0); for (int i = 0; i < m; i++) bits[(size_t)ord[i] / 8] |= (unsigned char)(1u << (ord[i] % 8)); std::string o = "A"; char b[4]; for (unsigned char c : bits) { snprintf(b, sizeof b, "%02x", c); o += b; } return o;
  }
  Json part_update(const Json& b) {   // POST /admin/partver {"parts":{"e3":{"updates":2,"tokens":5120}, ...}}: the islands' coordinator says which parts it just trained
    std::lock_guard<std::mutex> lk(mu_); const long long now_s = unix_s(); size_t n = 0;
    for (auto& kv : b.get("parts").o) { if (kv.first.size() > 12) continue; PartInfo& p = part_info_[kv.first]; p.at = now_s; p.updates += (long)kv.second.get("updates").num(); p.tokens += kv.second.get("tokens").num(); n++; if (part_info_.size() > 512) break; }
    if (n) dirty_ = true; return Json::object().set("ok", true).set("parts", (double)n);
  }
  Json parts_json() { Json a = Json::array(); for (auto& [name, p] : part_info_) a.push(Json::object().set("part", name).set("at", (double)p.at).set("updates", (double)p.updates).set("tokens", p.tokens)); return a; }
  void set_serve_experts(int m) { std::lock_guard<std::mutex> lk(mu_); if (m < 0) m = 0; if (m != serve_experts_m_) { serve_experts_m_ = m; dirty_ = true; log("serving with %s", m ? ("the " + std::to_string(m) + " experts a prompt needs most (the others are not asked)").c_str() : "all experts"); } }
  int serve_experts() { std::lock_guard<std::mutex> lk(mu_); return serve_experts_m_; }
  Json corpus_set(const Json& b) { return set_corpus(b); }
  // POST /admin/credit {"credits":{"web:ID": tokens, ...}}: the islands' coordinator says which work packages it integrated (browsers "web:", native islands "key:")
  Json account_credit(const Json& b) { double er; { std::lock_guard<std::mutex> lk(mu_); er = policy_.earn_rate; } size_t n = 0; for (auto& [id, v] : b.get("credits").o) { double t = v.num() * er; const bool web = id.rfind("web:", 0) == 0; if (web) { std::lock_guard<std::mutex> lk(mu_); const double now = (double)time(nullptr); auto& w = web_earn_[id]; if (now - w.first > 3600) w = {now, 0.0}; t = std::max(0.0, std::min(t, kWebEarnPerHour - w.second)); w.second += t; if (web_earn_.size() > 50000) web_earn_.clear(); } if (t <= 0) continue; accounts_.credit(id, web ? "web" : id.rfind("key:", 0) == 0 ? "key" : "node", t); n++; } return Json::object().set("ok", true).set("accounts", (double)n); }
  // POST /admin/spend {"id", "tokens"}: tokens > 0 pays (ok false if the account holds less), tokens < 0 gives some back; POST /admin/account {"id"}: what the account holds
  Json account_spend(const Json& b) { const std::string id = b.get("id").s; const double t = b.get("tokens").num(); double rem = 0; bool ok = true; if (t > 0) ok = accounts_.spend(id, t, rem); else { accounts_.refund(id, -t); rem = accounts_.balance(id); } return Json::object().set("ok", ok).set("balance", rem); }
  bool account_via_node(const Headers& h, Json& r) { const Asker w = identify(h); if (!(w.member && !w.bad && w.kind == Who::Node)) return false; Json q = Json::object(); q.set("id", w.key); r = account_get(q); r.set("account", net::disp(w.key)); r.set("via_node", true); return true; }
  Json account_get(const Json& b) { Account a; const std::string id = b.get("id").s; if (!accounts_.get(id, a)) return Json::object().set("ok", true).set("known", false).set("balance", 0.0); double pc, er; { std::lock_guard<std::mutex> lk(mu_); pc = policy_.prompt_cost; er = policy_.earn_rate; }
    return Json::object().set("ok", true).set("known", true).set("balance", a.balance).set("earned", a.earned).set("spent", a.spent).set("packages", (double)a.packages).set("requests", (double)a.requests).set("prompt_cost", pc).set("earn_rate", er); }
  std::string nodes_ledger() { return ledger_all().dump(); }
  std::string expertmap() { std::lock_guard<std::mutex> lk(mu_); if (expertmap_.empty()) { std::ifstream f(dir_ + "/expertmap.json"); expertmap_.assign(std::istreambuf_iterator<char>(f), {}); if (!expertmap_.empty()) { try { Json j = Json::parse(expertmap_); load_tok_table_locked(j); expert_summary_ = Json::object().set("at", j.get("at").num()).set("version", j.get("version").num()).set("balance", j.get("balance").num()).set("experts", j.get("experts")).set("chunks", (double)j.get("chunks").o.size()); } catch (std::exception&) { expertmap_.clear(); } } } return expertmap_.empty() ? "{}" : expertmap_; }
  bool int8_enabled() { std::lock_guard<std::mutex> lk(mu_); return int8_; }
  // The trainer asks, now and then: should it hold still for a moment? Yes when the int8 snapshot is older than int8_every_s_ (or there is none): the shards then keep one version, every node
  // makes its int8 copy of it (a node quantizes a shard that has not changed for a few seconds), the leader starts serving it, and the trainer goes on. At most 15 minutes; then it tries again in 30.
  void set_int8_every(double hours) { std::lock_guard<std::mutex> lk(mu_); const double v = std::max(0.005, std::min(hours, 24.0 * 30)) * 3600; if (v != int8_every_s_) { int8_every_s_ = v; dirty_ = true; log("int8 snapshots every %.2f h from now on", v / 3600.0); } }
  double int8_every_h() { std::lock_guard<std::mutex> lk(mu_); return int8_every_s_ / 3600.0; }
  bool int8_hold() {
    static const bool no_int8 = getenv("SYNCZERO_NO_INT8") != nullptr; if (no_int8) return false;   // (no node makes int8 copies: nothing to wait for)
    std::lock_guard<std::mutex> lk(mu_); if (!int8_ || !training_.load() || gate_blocked_locked()) { int8_hold_since_ = 0; return false; } const double t = now();
    if (int8_hold_since_ > 0) { if (t - int8_hold_since_ > 900) { int8_hold_since_ = 0; int8_snap_at_ = t - int8_every_s_ + 7200; log("the int8 snapshot was not ready after 15 minutes: training goes on, the next try in 2 hours (do the nodes have room and write budget for the int8 copies?)"); return false; } return true; }
    if (int8_snap_at_ == 0 || t - int8_snap_at_ >= int8_every_s_) { int8_hold_since_ = t; log("int8 snapshot: the trainer holds still until every node has its int8 copy of this version"); return true; }
    return false; }
  bool set_int8(bool on) { std::lock_guard<std::mutex> lk(mu_); if (int8_ == on) return true; int8_ = on; dirty_ = true; update_epoch_locked(); log("int8 serving %s", on ? "on: the model is served from its int8 copies once every shard has one" : "off: the model is served in float32"); return true; }
  // How the experts are loaded: the token slots every expert took (training and serving, since the nodes started), summed over the nodes; share = its part of the block's slots; balance = the busiest expert's share times
  // the number of experts (1.0: perfectly even; the number of experts: one expert does everything).
  Json experts_load() {
    std::vector<Node> live; { std::lock_guard<std::mutex> lk(mu_); for (auto& [nm, n] : nodes) if (alive(n)) live.push_back(n); }
    std::map<int, std::map<int, uint64_t>> tot; int E = 0; { std::lock_guard<std::mutex> lk(mu_); E = cfg.experts; }
    for (auto& n : live) { auto r = rpcm(n.host, n.port, "MOESTATS", nullptr, 1000, 5000); if (!r.ok) continue; std::istringstream is(r.payload); int l, e; unsigned long long c; while (is >> l >> e >> c) tot[l][e] += c; }
    Json layers = Json::array();
    for (auto& [l, m] : tot) { uint64_t sum = 0, mx = 0; for (auto& [e, c] : m) { sum += c; mx = std::max(mx, c); } Json counts = Json::array(); for (int e = 0; e < E; e++) counts.push((double)(m.count(e) ? m[e] : 0));
      layers.push(Json::object().set("layer", l).set("slots", (double)sum).set("counts", counts).set("balance", sum && E ? (double)mx * E / (double)sum : 0.0)); }
    return Json::object().set("experts", E).set("topk", cfg.topk).set("layers", layers);
  }
  bool forgive(const std::string& id) { std::lock_guard<std::mutex> lk(mu_); std::string hit; for (auto& d : distrust_) if (d == id || d.rfind(id, 0) == 0) { hit = d; break; } if (hit.empty()) return false; distrust_.erase(hit); auto it = nodes.find(hit); if (it != nodes.end()) it->second.distrusted = false; dirty_ = true; log("node %s is trusted again (the owner forgave it)", net::disp(hit).c_str()); return true; }
  bool maintenance() const { return maintenance_.load(); }
  void train_report(const Json& j) {
    training_beat_ = now(); if (j.get("keepalive").b) return;
    if (j.get("active").b && !j.get("route").a.empty() && j.get("tps").num() > 0) {   // TOKEN ACCOUNTS: a training step integrated: its tokens are shared among the nodes that computed it
      double er; { std::lock_guard<std::mutex> lk2(mu_); er = policy_.earn_rate; } const double each = er * j.get("tps").num() / (double)j.get("route").a.size(); for (auto& id : j.get("route").a) accounts_.credit(id.s, "node", each);
    }
    if (!j.get("used").o.empty()) { std::lock_guard<std::mutex> lk2(mu_); for (auto& [n, v] : j.get("used").o) if (data_size_.count(n)) data_used_[n] += v.num(); used_dirty_ = true; }   // (which chunks of the corpus the training sampled, and how many bytes of each)   // (a trainer says that it is alive, also while one step takes long)
    std::lock_guard<std::mutex> lk(trmu_); int step = (int)j.get("step").num();
    if (step <= train_.step) train_.hist.clear();   // a new run (or a redone step) starts the curve again
    train_.active = j.get("active").b; if (!j.get("trainer").s.empty()) train_.trainer = j.get("trainer").s; train_.step = step; train_.steps = (int)j.get("steps").num(); train_.loss = j.get("loss").num(); train_.gnorm = j.get("gnorm").num();
    train_.lr = j.get("lr").num(); train_.tok_s = j.get("tok_s").num(); train_.updated = now();
    train_.hist.push_back(train_.loss); while (train_.hist.size() > 200) train_.hist.pop_front();
    { const long tps = (long)j.get("tps").num(); std::lock_guard<std::mutex> lt(totmu_);   // tokens used: the steps since the last report x the tokens of a step (a report from an earlier step than the last: a run that starts again - counted from there)
      if (tps > 0 && step > totals_.last_step) totals_.trained += (double)(step - totals_.last_step) * (double)tps; totals_.last_step = step; totals_touch(); }
  }
  void req_begin(uint64_t id, int prompt_tokens) { std::lock_guard<std::mutex> lk(rmu_); last_req_t_ = now(); ReqInfo r; r.id = id; r.start = now(); r.prompt_tokens = prompt_tokens; active_reqs_[id] = r; }
  void req_version(uint64_t id, long v) { std::lock_guard<std::mutex> lk(rmu_); auto it = active_reqs_.find(id); if (it == active_reqs_.end()) return; if (it->second.version >= 0 && it->second.version != v) it->second.moves++; it->second.version = v; }
  void req_progress(uint64_t id, int new_tokens) { std::lock_guard<std::mutex> lk(rmu_); auto it = active_reqs_.find(id); if (it != active_reqs_.end()) it->second.new_tokens = new_tokens; }
  void req_end(uint64_t id, const std::string& err) {
    std::lock_guard<std::mutex> lk(rmu_); auto it = active_reqs_.find(id); if (it == active_reqs_.end()) return; last_req_t_ = now();
    ReqInfo r = it->second; r.end = now(); r.error = err; active_reqs_.erase(it); recent_reqs_.push_back(r); while (recent_reqs_.size() > 20) recent_reqs_.pop_front();
    { std::lock_guard<std::mutex> lt(totmu_); totals_.served_prompt += r.prompt_tokens; totals_.served_new += r.new_tokens; totals_.requests++; served_hist_.push_back({r.end, r.new_tokens}); while (!served_hist_.empty() && r.end - served_hist_.front().first > 300) served_hist_.pop_front(); totals_touch(); }
  }
  // Every shard must exist, have a live copy at its latest version, and ALL shards must be at the
  // same version - otherwise layers of two different models would be mixed.
  bool consistent(std::string& msg) {
    std::lock_guard<std::mutex> lk(mu_); long v = -1;
    for (auto& shard : shard_names(cfg)) {
      Sh& s = sh[shard];
      if (!s.created) { msg = "shard " + shard + " does not exist yet"; return false; }
      int fresh = 0; for (auto& [nm, n] : nodes) if (alive(n) && fresh_on(n, shard)) fresh++;
      if (!fresh) { msg = "shard " + shard + " has no live copy at its latest version"; return false; }
      if (v < 0) v = s.version;
      else if (s.version != v) { msg = "shards are at different versions (" + shard + " is at " + std::to_string(s.version) + ", others at " + std::to_string(v) + ")"; return false; }
    }
    msg = "all shards at version " + std::to_string(v); return true;
  }
  // Take the model out of service for a weight update / bring it back (only if consistent).
  // Resuming first waits until EVERY live node has sent a heartbeat after this request (so the shard
  // versions we check are what the workers hold now, not a stale view from before the update).
  bool set_maintenance(bool on, std::string& msg) {
    if (on) { maintenance_ = true; log("MAINTENANCE on: model out of service"); msg = "maintenance on"; return true; }
    const double t0 = now();
    for (int i = 0; i < 80; i++) {
      bool all_reported = true;
      { std::lock_guard<std::mutex> lk(mu_); for (auto& [nm, n] : nodes) if (alive(n) && n.last < t0) all_reported = false; }
      if (all_reported) {
        if (consistent(msg)) { maintenance_ = false; log("MAINTENANCE off: back in service (%s)", msg.c_str()); return true; }
        log("MAINTENANCE stays on: %s", msg.c_str()); return false;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    msg = "timed out waiting for node heartbeats"; return false;
  }
  // Training mode: a trainer that keeps its working state in the workers' RAM does not touch the disk copies; the model stays in service and is served at
  // an epoch (see update_epoch_locked): the live version at first, then every snapshot the trainer publishes. Turning it off waits (like maintenance off)
  // until every live node has reported after the request and the model is consistent, so the version the sessions move to is the one the workers hold.
  bool set_training(bool on, std::string& msg, const std::string& trainer = "") {
    if (on) {
      if (maintenance_) { msg = "the model is in maintenance mode"; return false; }
      { std::lock_guard<std::mutex> lk(mu_);   // ONE trainer at a time: a second one is refused while the first keeps reporting (a silent one - crashed, cut off - can be replaced)
        if (training_ && !trainer.empty() && !trainer_id_.empty() && trainer != trainer_id_ && now() - training_beat_.load() < kTrainerFreshS) { msg = "another trainer (" + trainer_id_ + ") is running: only one run may train the model at a time (it reported " + std::to_string((int)(now() - training_beat_.load())) + " s ago; one that stays silent for " + std::to_string((int)kTrainerFreshS) + " s is taken to be gone)"; return false; } }
      if (!consistent(msg)) return false;   // there must be a complete model to keep serving
      { std::lock_guard<std::mutex> lk(mu_); trainer_id_ = trainer; training_beat_ = now(); training_ = true; update_epoch_locked(); msg = "training mode on: serving version " + std::to_string(epoch_); }
      log("TRAINING on: the model stays in service (%s)", msg.c_str()); return true;
    }
    if (!training_) { msg = "training mode was not on"; return true; }
    const double t0 = now();
    for (int i = 0; i < 80; i++) {
      bool all_reported = true;
      { std::lock_guard<std::mutex> lk(mu_); for (auto& [nm, n] : nodes) if (alive(n) && n.last < t0) all_reported = false; }
      if (all_reported) {
        if (consistent(msg)) { std::lock_guard<std::mutex> lk(mu_); training_ = false; update_epoch_locked(); log("TRAINING off: back to the live model (%s)", msg.c_str()); return true; }
        log("TRAINING stays on: %s", msg.c_str()); return false;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    msg = "timed out waiting for node heartbeats"; return false;
  }
  // Grow the model while the swarm runs (docs/DESIGN.md, "Growing the model"). The grown model computes exactly what the old one did, so answers do not
  // change. Blocks are appended on top: new shards, created by the ordinary INIT with zero output projections at the new version. A wider MLP rewrites
  // every block shard. One fresh copy of each existing shard is prepared (GROWSTAGE) and only when ALL are ready are they committed, so a failure
  // before that changes nothing; every shard goes up one version (the other replicas fall behind and are repaired by the usual FETCH). The model is out
  // of service (503) meanwhile. Not covered: a leader change or a worker crash in the middle of the commit phase (run it again).
  bool grow(int add_layers, int new_ff, uint64_t gseed, std::string& msg, int widen = 0, int experts = 0, int topk = 2, int egroup = 0, int split = -1) {
    if (split >= 0) {
      if (!cfg.moe() || cfg.egroup > 0 || split >= cfg.experts || cfg.experts >= 256 || add_layers || new_ff || widen || experts || egroup) { msg = "--split-expert J (0..experts-1) copies expert J of every block into a new expert, in a model that has its experts inside its blocks (not in group shards); it is done on its own"; return false; }
      std::string old; { std::lock_guard<std::mutex> lk(mu_); for (auto& [nm, n] : nodes) if (alive(n) && n.proto < 2) old += (old.empty() ? "" : ", ") + nm; }
      if (!old.empty()) { msg = "these nodes run a release older than 0.7: " + old + " (update them first)"; return false; }
    } else if (egroup) {
      if (!cfg.moe() || cfg.egroup > 0 || egroup < 1 || egroup >= cfg.experts || add_layers || new_ff || widen || experts) { msg = "--expert-group G (1 .. experts-1) moves the experts of a swarm that has them inside its blocks into group shards; it is done on its own, once"; return false; }
      std::string old; { std::lock_guard<std::mutex> lk(mu_); for (auto& [nm, n] : nodes) if (alive(n) && n.proto < 2) old += (old.empty() ? "" : ", ") + nm; }
      if (!old.empty()) { msg = "these nodes run a release older than 0.7: " + old + " (update them first)"; return false; }
    } else if (experts) {
      if (experts < 2 || experts > 256 || topk < 1 || topk > experts || add_layers || new_ff || widen || cfg.moe()) { msg = "--experts N (2..256) with --topk K (1..N) turns a dense model into a mixture of experts; it is done on its own, once"; return false; }
      std::string old; { std::lock_guard<std::mutex> lk(mu_); for (auto& [nm, n] : nodes) if (alive(n) && n.proto < 2) old += (old.empty() ? "" : ", ") + nm; }
      if (!old.empty()) { msg = "these nodes run a release older than 0.7 and cannot hold experts: " + old + " (update them first)"; return false; }
    } else if (widen) { if (widen < 2 || widen > 8 || add_layers || new_ff) { msg = "--widen K (2..8) multiplies the width (d, heads) and is done on its own, not together with --add-layers or --ff"; return false; } }
    else if (add_layers < 0 || (new_ff && new_ff < cfg.ff) || (!add_layers && !new_ff) || add_layers > 64) { msg = "give --add-layers N (1..64) and/or --ff NEW (not smaller than " + ffs(cfg) + ")"; return false; }
    if (new_ff == cfg.ff) new_ff = 0;
    if (maintenance_ || training_) { msg = "a weight update (push, training or another growth) is in progress"; return false; }
    if (!quorum_) { msg = "no quorum: most electable nodes are not reachable"; return false; }
    Config oc = cfg, nc = cfg; nc.layers += add_layers; if (new_ff) nc.ff = new_ff; if (widen) nc = widened_config(oc, widen); if (experts) { nc.experts = experts; nc.topk = topk; } if (egroup) nc.egroup = egroup; if (split >= 0) { nc.experts = cfg.experts + 1; nc.split = split; }
    if (!consistent(msg)) return false;
    { std::string m2; set_maintenance(true, m2); }
    long V = 0; std::vector<std::pair<std::string, Node>> holders; std::string why;
    { std::lock_guard<std::mutex> lk(mu_);
      for (auto& shard : shard_names(oc)) {
        V = sh[shard].version; Node* best = nullptr;
        for (auto& [nm, n] : nodes) if (alive(n) && fresh_on(n, shard) && (!best || n.shards.size() < best->shards.size())) best = &n;
        if (!best) { why = "shard " + shard + " has no live fresh copy"; break; }
        holders.push_back({shard, *best});
      } }
    auto fail = [&](const std::string& m) { msg = m; maintenance_ = false; log("GROW failed: %s", m.c_str()); return false; };
    if (!why.empty()) return fail(why);
    const long newver = V + 1; long ostep = -1; std::vector<std::pair<std::string, Node>> staged;
    const std::string cfgs = std::to_string(oc.vocab) + " " + std::to_string(oc.d) + " " + std::to_string(oc.layers) + " " + std::to_string(oc.heads) + " " + std::to_string(oc.ctx) + " " + ffs(oc) + " " +
                             std::to_string(nc.vocab) + " " + std::to_string(nc.d) + " " + std::to_string(nc.layers) + " " + std::to_string(nc.heads) + " " + std::to_string(nc.ctx) + " " + ffs(nc);
    for (auto& [shard, n] : holders) {   // phase 1: prepare everywhere
      auto r = rpcm(n.host, n.port, "GROWSTAGE " + shard + " " + std::to_string(newver) + " " + std::to_string(gseed) + " " + cfgs, nullptr, 2000, 300000);
      if (!r.ok) { for (auto& [s2, n2] : staged) rpcm(n2.host, n2.port, "GROWABORT " + s2); return fail("preparing " + shard + " failed: " + r.line); }
      staged.push_back({shard, n}); ostep = std::max(ostep, atol(r.line.c_str() + 2));
      if (egroup && shard.size() > 1 && shard[0] == 'l') for (int gi = 0; gi < nc.groups(); gi++) staged.push_back({"l" + std::to_string(atoi(shard.c_str() + 1)) + "g" + std::to_string(gi), n});   // (the same node staged the block's new group shards too)
    }
    for (auto& [shard, n] : staged) {   // phase 2: commit (idempotent, retried)
      bool ok = false; std::string last;
      for (int i = 0; i < 5 && !ok; i++) { auto r = rpcm(n.host, n.port, "GROWCOMMIT " + shard + " " + std::to_string(newver), nullptr, 2000, 300000); ok = r.ok; last = r.line; if (!ok) std::this_thread::sleep_for(std::chrono::milliseconds(500)); }
      if (!ok) { msg = "growth is incomplete: committing " + shard + " failed (" + last + "); the model stays out of service, run the same command again"; log("GROW incomplete: %s", msg.c_str()); return false; }
    }
    { std::lock_guard<std::mutex> lk(mu_);   // the new model: configuration, one version up everywhere, the new blocks to be created
      cfg = nc; cfg.split = -1;
      for (auto& [shard, n] : staged) { sh[shard].version = newver; nodes[n.name].shards[shard] = newver; if (egroup) { sh[shard].created = true; sh[shard].zero = false; } }
      for (int l = oc.layers; l < nc.layers; l++) for (int gi = -1; gi < nc.groups(); gi++) { Sh& g = sh["l" + std::to_string(l) + (gi >= 0 ? "g" + std::to_string(gi) : std::string())]; g.created = false; g.version = newver; g.zero = true; g.gseed = gseed; g.ostep = ostep; }   // (the block's shard and, with experts in group shards, its groups)
      save(); }
    log("GROW: %d new block(s), ff %d -> %d, d %d -> %d, every shard now at version %ld (optimizer step %ld)", add_layers, oc.ff, nc.ff, oc.d, nc.d, newver, ostep);
    for (int i = 0; i < 300; i++) { std::string m2; if (consistent(m2)) break; std::this_thread::sleep_for(std::chrono::milliseconds(200)); }   // the reconciler creates the new blocks
    if (!set_maintenance(false, msg)) { msg = "grown, but the model is not back in service yet: " + msg; return false; }
    msg = "grown to " + std::to_string(nc.layers) + " layers, d " + std::to_string(nc.d) + ", ff " + ffs(nc) + "; every shard at version " + std::to_string(newver) + " (replicas are being repaired)";
    return true;
  }
  bool replication_auto() { std::lock_guard<std::mutex> lk(mu_); return rep_auto_; } int replication_auto_max() { std::lock_guard<std::mutex> lk(mu_); return rep_auto_max_; }
  void set_replication_auto(bool on, int mx) { std::lock_guard<std::mutex> lk(mu_); rep_auto_ = on; if (mx >= 2) rep_auto_max_ = mx; save(); log("automatic replication %s (up to %d nodes)", on ? "on" : "off", rep_auto_max_); }
  void set_replication(int r) { std::lock_guard<std::mutex> lk(mu_); R = r; save(); log("replication factor set to %d", r); }

  // The route of a request: the shards cut into runs, each run on a node that holds it, so that the sum of the round trips (from the leader's node through the nodes and back) plus a small price for each hop and
  // for each node's load is the smallest there is (src/route.hpp). A pair nobody has measured counts as a short distance, so that fewer hops win; nodes that are dead, suspect or in `bad` are not used.
  bool plan_route_locked(const std::set<std::string>& bad, std::vector<Seg>& out, std::string& err, long epoch = -1) {
    const auto order = shard_names(cfg); out.clear(); const double t = now();
    route::Problem pr; pr.shards = order.size(); pr.start = host_node_;
    for (auto& [nm, n] : nodes) {
      if (!alive(n) || n.suspect > t || bad.count(nm)) continue;
      route::NodeInfo ni; ni.name = nm; ni.holds.assign(order.size(), 0); bool any = false;
      for (size_t i = 0; i < order.size(); i++) if (ok_on(n, order[i], epoch)) { ni.holds[i] = 1; any = true; }
      if (!any) continue; ni.load = 0.001 * pack_key(n.sessions) + 0.0001 * n.inflight; pr.nodes.push_back(std::move(ni));   // (load only decides between equal routes)
    }
    pr.rtt = [this](const std::string& a, const std::string& b) { return rtt_between(a, b); };
    { double mx = 0; for (auto& [nm2, n2] : nodes) for (auto& [pe, ms] : n2.rtt) mx = std::max(mx, ms); if (mx > 0) pr.unknown_rtt = mx; }
    std::vector<route::Hop> hops; size_t miss = 0;
    if (!route::plan(pr, hops, miss)) { err = epoch < 0 ? "no live node holds a fresh copy of shard '" + order[miss] + "'" : "no live node can serve shard '" + order[miss] + "' at version " + std::to_string(epoch); return false; }
    for (auto& h : hops) { Node& n = nodes[h.node]; Seg sg; sg.node = n.name; sg.host = n.host; sg.port = n.port; sg.shards.assign(order.begin() + (long)h.from, order.begin() + (long)h.to); out.push_back(sg); }
    return true;
  }
  bool route_valid_locked(const std::vector<Seg>& route, long epoch = -1) {
    double t = now();
    for (auto& sg : route) { auto it = nodes.find(sg.node); if (it == nodes.end() || !alive(it->second) || it->second.suspect > t) return false; for (auto& sh_ : sg.shards) if (!ok_on(it->second, sh_, epoch)) return false; }
    return true;
  }
  void release_route_locked(Session& s) { for (auto& sg : s.route) { auto it = nodes.find(sg.node); if (it != nodes.end()) it->second.sessions--; } s.route.clear(); s.route_ok = false; }

 public:
  // ---- who is asking, and may they? ----
  // Only a MEMBER of the swarm may use the model: a machine that runs a node (docs/DESIGN.md, "One swarm, one model"). A member is
  //   - a request through a node's own API port from that same machine (the node vouches for it with a signature tied to the connection),
  //   - a request that carries the token of a node that is running right now (a node's operator on another device; it stops working when the node does),
  //   - a request over loopback to the leader's own machine (the operator of the machine that runs the leader), and the owner (the lease).
  // Everybody else - a browser, a script or a client on a machine that is not part of the swarm - is refused.
  struct Asker { Who kind = Who::Node; std::string key; bool member = false, bad = false; std::string why; };
  bool node_running_locked(const std::string& id) { auto it = nodes.find(id); return it != nodes.end() && alive(it->second); }
  Asker identify(const Headers& h) {
    auto get = [&](const char* k) -> std::string { auto it = h.find(k); return it == h.end() ? std::string() : it->second; };
    std::string bearer = get("x-api-key"); { const std::string a = get("authorization"); if (a.size() > 7 && strncasecmp(a.c_str(), "Bearer ", 7) == 0) bearer = a.substr(7); }
    const std::string peer = get(":peer"), conn = peer + ":" + get(":peerport"), via = get("x-swarm-client");   // via: set by a node's gateway: where the request really came from
    // "On this machine": over loopback, or to one of this machine's own addresses (such a connection comes from that same address). A request a gateway here forwards for a REMOTE client is not the operator's.
    const bool loop = (peer.rfind("127.", 0) == 0 || (!peer.empty() && peer == get(":local"))) && (via.empty() || via.rfind("127.", 0) == 0);
    Asker a; a.key = peer;
    if (bearer.rfind("L1.", 0) == 0) {   // the owner's lease: the owner is not limited by a budget
      std::string why; if (!owner_pk_.empty() && leases_.check(owner_pk_, std::set<std::string>(), bearer, why)) { a.kind = owner_free_ ? Who::Unlimited : Who::Node; a.key = owner_free_ || host_node_.empty() ? "owner" : host_node_; a.member = true; return a; }
      a.bad = true; a.why = owner_pk_.empty() ? "this swarm has no owner" : why; return a;
    }
    if (bearer.rfind("N1.", 0) == 0) {   // a node's token
      std::string id, sig; long exp = 0; if (!auth::parse_node_token(bearer, id, exp, sig)) { a.bad = true; a.why = "malformed node token"; return a; }
      if (exp < auth::unix_now()) { a.bad = true; a.why = "this node token has expired (make a new one with: synczero token)"; return a; }
      std::string pk; bool running = false; { std::lock_guard<std::mutex> lk(mu_); auto it = bound_pk_.find(id); if (it != bound_pk_.end()) pk = it->second; running = node_running_locked(id); }
      if (pk.empty()) { a.bad = true; a.why = "this swarm does not know the node '" + id.substr(0, 8) + "'"; return a; }
      if (!running) { a.bad = true; a.why = "the node '" + id.substr(0, 8) + "' is not running: the swarm is used by running a node, and a token only works while its node is part of the swarm"; return a; }
      { std::lock_guard<std::mutex> lk(tokmu_); if (tok_ok_.count(bearer)) { a.kind = Who::Node; a.key = id; a.member = true; return a; } }
      if (!crypto::verify_hex(pk, auth::node_token_message(id, exp), sig)) { a.bad = true; a.why = "this node token was not signed by the node's key"; return a; }
      { std::lock_guard<std::mutex> lk(tokmu_); if (tok_ok_.size() > 1024) tok_ok_.clear(); tok_ok_[bearer] = exp; }
      a.kind = Who::Node; a.key = id; a.member = true; return a;
    }
    { const std::string web = get("x-swarm-web");   // a BROWSER: its own token account, by the random ID it keeps (it starts at 0 and earns by helping: the helper page)
      if (!web.empty()) { if (!net::valid_web_id(web)) { a.bad = true; a.why = "this browser account ID is not valid"; return a; } a.kind = Who::Node; a.key = "web:" + web; a.member = true; return a; } }
    const std::string asr = get("x-swarm-node");   // a node vouches for a request from its own machine, bound to the connection it came over
    if (!asr.empty()) {
      std::string id, sig; long ts = 0; std::string pk; bool running = false;
      if (auth::parse_assertion(asr, id, ts, sig)) { std::lock_guard<std::mutex> lk(mu_); auto it = bound_pk_.find(id); if (it != bound_pk_.end()) pk = it->second; running = node_running_locked(id); }
      if (!pk.empty() && running && std::labs(auth::unix_now() - ts) <= 60 && crypto::verify_hex(pk, auth::assertion_message(id, ts, conn), sig)) { a.kind = Who::Node; a.key = id; a.member = true; return a; }
    }
    if (loop) { a.member = true; a.kind = owner_free_ ? Who::Unlimited : Who::Node; a.key = owner_free_ || host_node_.empty() ? "local" : host_node_; return a; }
    if (net::private_address(peer) && (via.empty() || net::private_address(via))) {   // somebody on the owner's own network (the dashboard in the owner's browser): free with lan-free on, otherwise paid by the node that runs this leader, from what that node earned by training
      if (lan_free_) { a.member = true; a.kind = Who::Unlimited; a.key = "lan"; return a; }
      if (!host_node_.empty()) { a.member = true; a.kind = Who::Node; a.key = host_node_; return a; } }
    return a;   // not a member
  }
  static constexpr int kMaxActive = 256;   // sessions in flight before the leader says "later"
  Admission admit_request(const Headers& h, int prompt_tokens, int max_tokens) {
    Admission ad; Asker w = identify(h);
    if (w.bad) { ad.ok = false; ad.code = 401; ad.message = w.why; return ad; }
    if (!w.member) { ad.ok = false; ad.code = 403; ad.message = "the swarm is used by running a node of it: start one on this machine (synczero node --disk .. --ram .. --threads ..) and talk to its API address, or use `synczero ask`"; return ad; }
    double pc; { std::lock_guard<std::mutex> lk(mu_); pc = policy_.prompt_cost; }
    if (active_.load() >= kMaxActive) { ad.ok = false; ad.code = 429; ad.message = "the swarm is serving as many requests as it can: try again in a moment"; ad.retry_after = 2; return ad; }
    static const bool free_all = [] { const char* e = getenv("SYNCZERO_FREE_ASKS"); return e && *e && std::string(e) != "0"; }();   // (tests only: every question is free)
    if (free_all) w.kind = Who::Unlimited;
    ad.cost = std::max(1, max_tokens) + pc * prompt_tokens; ad.who = (int)w.kind; ad.key = w.key;
    if (w.kind == Who::Node) {   // a participant pays from its token account (src/accounts.hpp): what it earned by helping to train
      double rem = 0; const bool ok = accounts_.spend(w.key, ad.cost, rem); char b[200]; snprintf(b, sizeof b, "x-tokens-remaining: %.0f\r\n", rem); ad.headers = b;
      if (!ok) { ad.ok = false; ad.code = 402; ad.retry_after = 0; ad.message = "the token account of " + net::disp(w.key) + " holds " + std::to_string((long)rem) + " tokens and this request needs " + std::to_string((long)std::ceil(ad.cost)) + ": tokens are earned by helping to train the swarm (a node by computing training steps, a browser by opening the helper page) - nothing is spent that was not earned"; }
    }
    return ad;
  }
  void settle_request(const Admission& ad, int prompt_tokens, int new_tokens) {
    double pc; { std::lock_guard<std::mutex> lk(mu_); pc = policy_.prompt_cost; }
    if ((Who)ad.who == Who::Node) accounts_.refund(ad.key, ad.cost - (new_tokens + pc * prompt_tokens));   // (the part of the reservation that was not used)
  }
  // The owner changes the policy: POST /admin/budget {"capacity":N,"train_reserve":f,"burst_s":s,"ramp_s":r,"prompt_cost":c}
  Json set_budget(const Json& b) {
    std::lock_guard<std::mutex> lk(mu_); BudgetPolicy q = policy_;
    if (!b.get("capacity").is_null()) q.capacity = b.get("capacity").num(); if (!b.get("train_reserve").is_null()) q.train_reserve = b.get("train_reserve").num();
    if (!b.get("burst_s").is_null()) q.burst_s = b.get("burst_s").num();
    if (!b.get("ramp_s").is_null()) q.ramp_s = b.get("ramp_s").num(); if (!b.get("prompt_cost").is_null()) q.prompt_cost = b.get("prompt_cost").num(); if (!b.get("earn_rate").is_null()) q.earn_rate = b.get("earn_rate").num(); if (b.get("lan_free").t == Json::Bool) { lan_free_ = b.get("lan_free").b; dirty_ = true; } if (b.get("owner_free").t == Json::Bool) { owner_free_ = b.get("owner_free").b; dirty_ = true; }
    q.clamp(); policy_ = q; dirty_ = true; rates_t_ = 0; update_budget_locked(); log("BUDGET policy: %s", policy_.line().c_str());
    return Json::object().set("capacity", policy_.capacity).set("train_reserve", policy_.train_reserve).set("burst_s", policy_.burst_s).set("ramp_s", policy_.ramp_s).set("prompt_cost", policy_.prompt_cost).set("earn_rate", policy_.earn_rate).set("lan_free", lan_free_).set("owner_free", owner_free_);
  }
  // The owner says that the swarm trains by itself (POST /admin/intent {"on":true,"args":"--batch 8 --lr 3e-3"}) or no longer does ({"on":false}). It is part of the replicated state:
  // a node that holds the owner's key runs the trainer whenever the swarm is awake, also after everything was stopped and started again (docs/DESIGN.md, "A living model that hibernates").
  Json set_intent(const Json& b, int& code) {
    const bool on = b.get("on").b; std::string args = intent::normalize(b.get("args").s), why;
    if (on && !intent::valid(args, why)) { code = 400; return Json::object().set("ok", false).set("message", "not a standing run's options: " + why); }
    { std::lock_guard<std::mutex> lk(mu_); intent_on_ = on; intent_args_ = on ? args : ""; dirty_ = true; }
    log("TRAINING by itself: %s%s", on ? "on" : "off", on && !args.empty() ? (" (" + args + ")").c_str() : "");
    return Json::object().set("ok", true).set("on", on).set("args", on ? args : "");
  }
  // The owner allows a node to train (POST /admin/trainer {"allow":"NODE"}), takes the permission back ({"remove":"NODE"}): NODE is the ID or the start of it as `ctl status` shows it. The node's own key (the one bound to its
  // ID) may then sign the leases and admin calls of a training run - and nothing else. The list is part of the replicated state, so workers and every later leader know it.
  Json set_trainer(const Json& b, int& code) {
    const bool add = !b.get("allow").s.empty(); const std::string want = add ? b.get("allow").s : b.get("remove").s; std::lock_guard<std::mutex> lk(mu_);
    std::string id; int n = 0; for (auto& kv : add ? bound_pk_ : trainers_) if (kv.first.rfind(want, 0) == 0 && !want.empty()) { id = kv.first; n++; }
    if (n != 1) { code = n ? 409 : 404; return Json::object().set("ok", false).set("message", n ? "'" + want + "' matches more than one node: give more of its ID" : add ? "this swarm does not know a node '" + want + "' (ctl status lists the nodes)" : "no node '" + want + "' is allowed to train"); }
    if (add) trainers_[id] = bound_pk_[id];
    else { trainers_.erase(id); const std::string tid = "auto-" + id.substr(0, 8);
      if (training_ && trainer_id_ == tid) { training_ = false; trainer_id_.clear(); update_epoch_locked(); }
      { std::lock_guard<std::mutex> tl(trmu_); if (train_.trainer == tid) train_.active = false; } }   // (the run of a node that may not train any more cannot let go of the training mode itself: its credential is refused now)
    dirty_ = true; log("TRAINER node %s %s", net::disp(id).c_str(), add ? "may train from now on (the owner allowed it)" : "may not train any more (the owner took it back)");
    return Json::object().set("ok", true).set("node", id).set("allowed", add);
  }
  bool unbind(const std::string& id) { std::lock_guard<std::mutex> lk(mu_); trainers_.erase(id); const bool had = bound_pk_.erase(id) > 0; if (had) { dirty_ = true; log("node %s was unbound from its key by the owner", net::disp(id).c_str()); } return had; }

  // ---- the corpus (docs/DESIGN.md, "The corpus lives in the swarm"): the owner adds chunks, anybody may read the manifest and ask who holds what ----
  // POST /admin/data/place {"bytes":N}: a name for the next chunk and a live node with room for it (the first copy goes there; the leader's repair makes the others)
  Json data_place(size_t bytes, int& code) {
    std::lock_guard<std::mutex> lk(mu_); Node* best = nullptr; double bl = 1e300;   // the node whose quota holds the least corpus so far gets the next chunk: the first copies spread out (the other copies are made by the repair)
    for (auto& [nm, n] : nodes) {
      if (!alive(n)) continue; if (n.quota && (double)n.quota - n.used - n.pending < (double)bytes) continue;
      const size_t held = n.data_placed + n.data_bytes;
      const double load = (double)held / (n.quota ? (double)n.quota : 1e12); if (load < bl) { bl = load; best = &n; }
    }
    if (!best) { code = 507; return Json::object().set("ok", false).set("message", "no live node has room for a chunk of " + std::to_string(bytes) + " bytes"); }
    best->pending += bytes; best->data_placed += bytes; dirty_ = true;
    const std::string cname = data::shard_name(next_data_++); if (placed_.size() > 200000) placed_.clear(); placed_[cname] = best->name;   // (remembered until the commit: then the node's chunk table here is brought up to date without asking the node for its whole list)
    return Json::object().set("ok", true).set("name", cname).set("node", best->name).set("host", best->host).set("port", best->port);
  }
  // POST /admin/data/commit {"shards":[{"name","size","hash"},...]}: these chunks (already stored on the node data_place named) are now part of the corpus, after the existing ones
  Json data_commit(const Json& b, int& code) {
    std::lock_guard<std::mutex> lk(mu_); std::set<std::string> seen; for (auto& d : data_) seen.insert(d.name); std::vector<data::Shard> add;
    for (auto& e : b.get("shards").a) {
      data::Shard d; d.name = e.get("name").s; d.size = (size_t)e.get("size").num(); d.hash = e.get("hash").s;
      const long id = data::valid_name(d.name) ? atol(d.name.c_str() + 1) : -1;
      if (id < 0 || id >= next_data_ || d.size == 0 || d.hash.size() != 32 || !seen.insert(d.name).second) { code = 400; return Json::object().set("ok", false).set("message", "bad chunk '" + d.name + "' (unknown, empty, or already part of the corpus)"); }
      add.push_back(d);
    }
    if (add.empty()) { code = 400; return Json::object().set("ok", false).set("message", "nothing to commit"); }
    for (auto& d : add) { data_.push_back(d); data_size_[d.name] = d.size; auto pi = placed_.find(d.name); if (pi != placed_.end()) { auto ni = nodes.find(pi->second); if (ni != nodes.end()) nd_set(ni->second, d.name, d.size); placed_.erase(pi); } } dirty_ = true; size_t total = 0; for (auto& d : data_) total += d.size;
    log("corpus: %zu chunk(s) added, now %zu chunks, %zu bytes", add.size(), data_.size(), total);
    return Json::object().set("ok", true).set("shards", data_.size()).set("bytes", total);
  }
  // ---- automatic cooling (docs/DESIGN.md, "Cooling the corpus"): when the corpus fills the disks, the oldest chunks go into erasure groups, so that each is stored once (plus parity) instead of R times ------------------
  // The decision is a function of numbers (tests/test_cooling.cpp): cooling is wanted when the corpus uses more than `above` of the swarm's disk quota. The newest 20% of the chunks stay as they are (the trainer has not
  // read them yet, and a young swarm may still be placing them); at most 4 groups per minute (each costs the coder node a read of K chunks); group size by the number of live nodes (every block on another node).
  static double cool_above() { const char* e = getenv("SYNCZERO_COOL_ABOVE"); const double v = e ? atof(e) : 0.6; return v > 0 ? v : 0.6; }
  static bool cooling_wanted(double stored_bytes, double quota_bytes, double above) { return quota_bytes > 0 && stored_bytes / quota_bytes > above; }
  static bool cool_shape(int nalive, int& k, int& m) { if (nalive >= 14) { k = 10; m = 4; return true; } if (nalive >= 8) { k = 6; m = 2; return true; } if (nalive >= 6) { k = 4; m = 2; return true; } k = m = 0; return false; }
  void auto_cool_tick() {
    if (!cool_ || cooling_.load()) return; const double t = now(); static const double every = [] { const char* e = getenv("SYNCZERO_COOL_EVERY_S"); return e ? std::max(1.0, atof(e)) : 60.0; }(); if (t - cool_t_ < every) return; cool_t_ = t;   // (a minute; tests make it shorter)
    int k = 0, m = 0;
    const bool dbg = getenv("SYNCZERO_COOL_DEBUG") != nullptr;   // (tests and the curious: say why a pass did nothing)
    { std::lock_guard<std::mutex> lk(mu_); if (maintenance_ || !quorum_ || data_.empty()) { if (dbg) log("cool: not now (maintenance %d quorum %d chunks %zu)", (int)maintenance_, (int)quorum_, data_.size()); return; }   // (training does not matter: cooling moves corpus chunks, not the model's shards)
      int nalive = 0; double stored = 0, quota = 0; bool always = false; for (auto& [x, n] : nodes) if (alive(n)) { nalive++; quota += (double)n.quota; always = always || n.always_on; for (auto& [dn, sz] : n.data) stored += (double)sz; }
      if (dbg) log("cool: %d alive, stored %.0f of %.0f (%.0f%%), threshold %.0f%%", nalive, stored, quota, quota > 0 ? 100 * stored / quota : 0.0, 100 * cool_above());
      if (!cooling_wanted(stored, quota, cool_above())) return;
      if (always) { if (t - cool_note_t_ > 3600) { cool_note_t_ = t; log("corpus cooling: the disks are %.0f%% full, but an always-on node keeps a copy of every chunk (so that the seed can wake the swarm alone): coding the others would save nothing", 100 * stored / quota); } return; }
      if (!cool_shape(nalive, k, m)) return; }
    cooling_ = true; std::thread([this, k, m] { int code = 0; try { Json r = data_cool(k, m, code, 4, 0.2); const int made = (int)r.get("groups").num(0), bad = (int)r.get("failed").num(0) + (int)r.get("skipped_no_room").num(0); if (made > 0) log("corpus cooling: %d group(s) made (disks above %.0f%% full)", made, 100 * cool_above()); if (made == 0 && bad > 0) { cool_t_ = now() + 300; log("corpus cooling: %d group(s) could not be made (%d failed, %d without room for the parity on the nodes that hold the chunks): trying again in about 5 minutes", bad, (int)r.get("failed").num(0), (int)r.get("skipped_no_room").num(0)); } } catch (std::exception&) {} cooling_ = false; }).detach();
  }
  bool set_cool(bool on) { std::lock_guard<std::mutex> lk(mu_); if (cool_ == on) return true; cool_ = on; dirty_ = true; log("automatic corpus cooling %s", on ? "on" : "off"); return true; }
  bool cool_enabled() { std::lock_guard<std::mutex> lk(mu_); return cool_; }
  // POST /admin/data/cool {"k":K,"m":M}: the chunks of the corpus that are not yet in an erasure group are put into groups of K (a last, shorter batch stays as it is). For each group one node that holds many of its chunks
  // makes the M parity chunks (DENCODE); the repair loop then spreads the blocks over different nodes and drops the surplus copies: afterwards every block exists once instead of R times (docs/DESIGN.md "Surviving churn").
  Json data_cool(int k, int m, int& code, int max_groups = 0, double keep_recent = 0.0) {   // max_groups > 0: at most that many groups; keep_recent: the newest share of the chunks stays outside (the automatic pass)
    auto fail = [&](int c, const std::string& msg) { code = c; return Json::object().set("ok", false).set("message", msg); };
    if (k < 2 || m < 1 || k + m > 64) return fail(400, "K must be at least 2, M at least 1, K + M at most 64");
    struct Plan { std::vector<std::string> names, hashes, holders, outn; std::vector<size_t> sizes; size_t len = 0; Node coder; };
    std::vector<Plan> plans; int skipped_for_room = 0;
    { std::lock_guard<std::mutex> lk(mu_); int nalive = 0; for (auto& [x, n] : nodes) if (alive(n)) { nalive++; if (n.always_on) return fail(409, "an always-on node keeps a copy of every chunk (so that the seed can wake the swarm alone): erasure coding would save nothing"); }
      if (nalive < k + m) return fail(409, "a group of " + std::to_string(k) + " + " + std::to_string(m) + " blocks needs that many live nodes (every block on another one); " + std::to_string(nalive) + " are alive");
      std::vector<const data::Shard*> loose; const size_t hot_from = keep_recent > 0 ? (size_t)((double)data_.size() * (1.0 - keep_recent)) : data_.size(); size_t pos = 0;
      for (auto& d : data_) { if (pos++ < hot_from && !group_of_.count(d.name)) loose.push_back(&d); }   // (data_ is in the order the chunks were added: the newest ones are the last)
      for (size_t i = 0; i + (size_t)k <= loose.size() && (max_groups <= 0 || (int)plans.size() < max_groups); i += (size_t)k) {
        Plan p; bool ok = true; std::map<std::string, int> score;
        for (int j = 0; j < k; j++) { const data::Shard& d = *loose[i + (size_t)j]; std::string hold; for (auto& [x, n] : nodes) if (alive(n)) { auto it = n.data.find(d.name); if (it != n.data.end() && it->second == d.size) { hold += (hold.empty() ? "" : ",") + n.host + ":" + std::to_string(n.port); score[x]++; } }
          if (hold.empty()) { ok = false; break; } p.names.push_back(d.name); p.sizes.push_back(d.size); p.hashes.push_back(d.hash); p.holders.push_back(hold); p.len = std::max(p.len, d.size); }
        if (!ok) continue;
        std::string best; int bs = -1;   // the coder: the node that holds most of the group's chunks AND has room for the M parity blocks it will store (a full node answers "quota exceeded")
        for (auto& [x, sc] : score) { const Node& cn = nodes[x]; const size_t need = (size_t)m * p.len; if (cn.quota && (double)cn.quota < (double)cn.used + (double)cn.pending + (double)need) continue; if (sc > bs) { bs = sc; best = x; } }
        if (best.empty()) {   // nobody that holds these chunks has room: any live node with room will do - DENCODE fetches the chunks from their holders (it only costs traffic)
          double bf = -1; for (auto& [x, n] : nodes) { if (!alive(n)) continue; const double fr = n.quota ? (double)n.quota - n.used - n.pending : 1e18; if (fr >= (double)((size_t)m * p.len) && fr > bf) { bf = fr; best = x; } } }
        if (best.empty()) { skipped_for_room++; continue; }   // (no node has room for the parity at all: the group waits)
        p.coder = nodes[best];
        for (int j = 0; j < m; j++) p.outn.push_back(data::shard_name(next_data_++));
        plans.push_back(std::move(p)); } }
    int made = 0, failed = 0; size_t chunks = 0, parity = 0;
    for (auto& p : plans) {
      std::string payload; for (size_t j = 0; j < p.names.size(); j++) payload += std::to_string(j) + " " + p.names[j] + " " + std::to_string(p.sizes[j]) + " " + p.hashes[j] + " " + p.holders[j] + "\n";
      std::string line = "DENCODE " + std::to_string(k) + " " + std::to_string(m) + " " + std::to_string(p.len); for (auto& o : p.outn) line += " " + o;
      const net::Reply r = rpcm(p.coder.host, p.coder.port, line, &payload, 1000, 600000);
      if (!r.ok) { failed++; log("DENCODE of %zu chunks on %s FAILED: %s", p.names.size(), net::disp(p.coder.name).c_str(), r.line.c_str()); continue; }
      std::vector<data::Shard> par; { std::istringstream rs(r.payload); std::string ln; while (std::getline(rs, ln)) { std::istringstream ls(ln); data::Shard d; if (ls >> d.name >> d.size >> d.hash && data::valid_name(d.name) && d.size == p.len && d.hash.size() == 32) par.push_back(d); } }
      if ((int)par.size() != m) { failed++; log("DENCODE on %s answered with %zu of %d parity chunks", net::disp(p.coder.name).c_str(), par.size(), m); continue; }
      std::lock_guard<std::mutex> lk(mu_); Group g; g.k = k; g.m = m; g.len = p.len; g.names = p.names;
      for (auto& d : par) { parity_[d.name] = d; g.names.push_back(d.name); nd_set(nodes[p.coder.name], d.name, d.size); parity += d.size; }
      groups_.push_back(g); index_groups(); dirty_ = true; made++; chunks += p.names.size();
      log("corpus: %d chunks and %d parity chunks (%zu bytes each) are an erasure group; the repair loop spreads them over different nodes", k, m, p.len); }
    code = 200; return Json::object().set("ok", true).set("groups", made).set("failed", failed).set("skipped_no_room", skipped_for_room).set("chunks", chunks).set("parity_bytes", parity)
        .set("message", made == 0 && failed == 0 ? "nothing to do: fewer than " + std::to_string(k) + " chunks are left outside a group" : std::to_string(made) + " groups of " + std::to_string(k) + " + " + std::to_string(m) + " blocks made" + (failed ? ", " + std::to_string(failed) + " failed (see the leader's log)" : "") + "; the swarm now spreads the blocks and drops the extra copies");
  }
  // POST /admin/data/source {dataset, revision, license, url, ...,"offset","bytes"}: where a part of the corpus came from - provenance the owner can read back (`synczero data sources`), kept in the replicated state.
  // Only known fields are kept, cut to a length: whatever the body says, a record stays small and one line.
  Json data_source(const Json& b, int& code) {
    std::lock_guard<std::mutex> lk(mu_);
    auto str = [&](const Json& j, const char* k, size_t max) { std::string s = j.get(k).s; if (s.size() > max) s.resize(max); for (auto& c : s) if ((unsigned char)c < 32) c = ' '; return s; };
    const std::string name = str(b, "dataset", 200);
    if (name.empty()) { code = 400; return Json::object().set("ok", false).set("message", "a source needs a name (\"dataset\")"); }
    if (sources_.size() >= 200) { code = 400; return Json::object().set("ok", false).set("message", "too many sources (200)"); }
    Json r = Json::object(); r.set("dataset", name).set("kind", str(b, "kind", 40)).set("revision", str(b, "revision", 80)).set("license", str(b, "license", 80)).set("url", str(b, "url", 300)).set("fetched", str(b, "fetched", 40)).set("tool", str(b, "tool", 80));
    r.set("text_bytes", b.get("text_bytes").num(0)).set("documents", b.get("documents").num(0)).set("partial", b.get("partial").b);
    Json files = Json::array(); size_t nf = 0; for (auto& e : b.get("files").a) { if (nf++ >= 20) break; files.push(Json::object().set("name", str(e, "name", 200)).set("text_bytes", e.get("text_bytes").num(0)).set("sha256", str(e, "sha256", 64))); }
    r.set("files", files).set("offset", b.get("offset").num(0)).set("bytes", b.get("bytes").num(0)).set("added", (double)auth::unix_now());
    sources_.push_back(r.dump()); dirty_ = true;
    log("corpus: source recorded: %s (license %s, %.0f bytes at offset %.0f)", name.c_str(), str(b, "license", 80).c_str(), b.get("bytes").num(0), b.get("offset").num(0));
    return Json::object().set("ok", true).set("sources", sources_.size());
  }
  Json data_clear() { std::lock_guard<std::mutex> lk(mu_); const size_t n = data_.size(); data_.clear(); data_size_.clear(); groups_.clear(); group_of_.clear(); parity_.clear(); lost_seen_.clear(); sources_.clear(); dirty_ = true; log("corpus: cleared (%zu chunks; the nodes drop them after the grace period)", n); return Json::object().set("ok", true).set("cleared", n); }
  // GET /data/manifest: the corpus in order: [[name,size,hash],...]
  std::string data_manifest() {
    std::lock_guard<std::mutex> lk(mu_); Json a = Json::array(); size_t total = 0;
    for (auto& d : data_) { a.push(Json::array().push(d.name).push(d.size).push(d.hash)); total += d.size; }
    return Json::object().set("total", total).set("shards", a).dump();
  }
  // POST /data/holders {"names":[...]}: for each chunk the live nodes that have it ("host:port", the less busy first)
  std::string data_holders(const Json& b) {
    std::lock_guard<std::mutex> lk(mu_); Json out = Json::object();
    for (auto& nm : b.get("names").a) {
      std::vector<const Node*> v; const auto sz = data_size_.find(nm.s); const size_t want = sz == data_size_.end() ? 0 : sz->second;
      if (want == 0) { out.set(nm.s, Json::array()); continue; }
      for (auto& [id, n] : nodes) if (alive(n)) { auto it = n.data.find(nm.s); if (it != n.data.end() && it->second == want) v.push_back(&n); }
      std::sort(v.begin(), v.end(), [](const Node* x, const Node* y) { return x->sessions + x->inflight < y->sessions + y->inflight; });
      Json h = Json::array(); for (auto* n : v) h.push(n->host + ":" + std::to_string(n->port)); out.set(nm.s, h);
    }
    return out.dump();
  }

  Session begin_session() {
    static std::atomic<uint64_t> ctr{0}; static const uint64_t base = ((uint64_t)std::random_device{}() << 32) ^ std::random_device{}();
    Session s; s.id = (base + 0x9E3779B97F4A7C15ull * (++ctr)) | 1; active_++; return s;
  }
  void set_batching(bool on) { batching_ = on; }
  void end_session(Session& s) {   // free its KV caches on the workers (they also expire on their own after 120 s)
    active_--;
    std::vector<Seg> r; { std::lock_guard<std::mutex> lk(mu_); r = s.touched; s.touched.clear(); release_route_locked(s); }
    for (auto& sg : r) rpcm(sg.host, sg.port, "END " + std::to_string(s.id), nullptr, 300, 500);
  }

  // One model step. `win` = the whole current window, `pos` = how many of its leading tokens are
  // already in the KV caches along the session's route; only the rest is sent (decode: 1 token).
  // Returns last-position logits. If a hop fails, the route is re-planned onto other replicas, whose
  // caches are cold ("nocache"), so the step restarts as a full prefill of the window - transparent
  // to the caller, no state is lost.
  void infer_step(Session& s, const std::vector<int>& win, int pos, std::vector<float>& logits) {
    if (maintenance_) throw ServiceUnavailable("model update in progress; try again shortly");
    if (batching_ && active_.load() >= 2 && s.route_ok && single_hop_us_.load() >= kBatchMinHopUs && infer_step_batched(s, win, pos, logits)) return;
    infer_step_single(s, win, pos, logits);   // alone, or the batch could not run: the robust path (re-routing, recovery, backpressure)
  }

  // ---- continuous batching ----
  // Concurrent sessions that sit on the same route are advanced together: ONE RUNB request per hop carries all
  // their rows, so each worker reads a layer's weights once for the whole batch (decode is memory/disk-bandwidth
  // bound: extra rows are nearly free). Any problem -> every member falls back to infer_step_single.
  std::string cfg_str() const { return std::to_string(cfg.vocab) + " " + std::to_string(cfg.d) + " " + std::to_string(cfg.layers) + " " + std::to_string(cfg.heads) + " " + std::to_string(cfg.ctx) + " " + ffs(cfg); }
  static std::string route_sig(const std::vector<Seg>& r, long epoch) { std::string k = std::to_string(epoch) + "|"; for (auto& sg : r) { k += sg.node + ":"; for (auto& x : sg.shards) k += x + ","; k += ";"; } return k; }
  bool infer_step_batched(Session& s, const std::vector<int>& win, int pos, std::vector<float>& logits) {
    BReq r(&s, &win, pos, &logits);
    { std::lock_guard<std::mutex> lk(bmu_); bq_.push_back(&r); if (!bthread_) { bthread_ = true; std::thread([this] { batcher_loop(); }).detach(); } }
    bcv_.notify_one();
    std::unique_lock<std::mutex> lk(r.m); r.cv.wait(lk, [&] { return r.done; });
    return r.ok;
  }
  void batcher_loop() {
    for (;;) {
      std::vector<BReq*> batch;
      { std::unique_lock<std::mutex> lk(bmu_);
        bcv_.wait(lk, [&] { return !bq_.empty(); });
        auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(kBatchWindowUs);   // steps of concurrent sessions land within ~1 ms of each other
        while ((int)bq_.size() < active_.load() && bq_.size() < kMaxBatch) if (bcv_.wait_until(lk, deadline) == std::cv_status::timeout) break;
        while (!bq_.empty() && batch.size() < kMaxBatch) { batch.push_back(bq_.front()); bq_.pop_front(); } }
      std::map<std::string, std::vector<BReq*>> groups;
      { std::lock_guard<std::mutex> lk(mu_); for (auto* r : batch) groups[route_sig(r->s->route, r->s->epoch)].push_back(r); }
      for (auto& kv : groups) { std::vector<BReq*> g = kv.second; std::thread([this, g] { run_group(g); }).detach(); }
    }
  }
  // FAN-OUT serving of the groups of one block (Config::egroup > 0): after the block's front the stream is an open record (src/model.hpp); instead of passing it from group node to group node, the record goes to all of
  // them at once (RUNY), each answers with its experts' outputs, and the sum is made here in expert order: the same bits as the chain, but the groups compute at the same time. SYNCZERO_NO_FANOUT=1 turns it off.
  static bool fanout_on() { static const bool off = getenv("SYNCZERO_NO_FANOUT") != nullptr; return !off; }
  bool fanout_allowed() { std::lock_guard<std::mutex> lk(mu_); for (auto& [nm, n] : nodes) if (alive(n) && n.proto < 3) return false; return true; }   // (RUNY is new in protocol 3: a swarm in the middle of a rolling update keeps the sequential chain)
  static bool is_group_seg(const Seg& sg) { if (sg.shards.empty()) return false; for (auto& sh_ : sg.shards) if (!shard_is_group(sh_)) return false; return true; }
  // `x` is the open record of R rows when route[h] is the first group segment. Returns the index of the last segment it handled (x is then the closed stream), or -1 (fseg, frep: the segment that failed and its reply).
  long fanout_block(const std::vector<Seg>& route, size_t h, std::string& x, int R, const std::string& cfgs, long epoch, size_t& fseg, net::Reply& frep) {
    size_t e = h; while (e < route.size() && is_group_seg(route[e])) { int gl = 0, gi = 0; shard_group(route[e].shards.back(), gl, gi); const bool last = gi + 1 >= cfg.groups(); e++; if (last) break; }
    const size_t m = e - h; { static std::atomic<bool> told{false}; if (m > 1 && !told.exchange(true)) log("serving: the groups of a block are computed at the same time on %zu nodes (RUNY)", m); }
    std::vector<net::Reply> reps(m); std::vector<std::thread> th; std::vector<std::string> lists(m);
    // the rows each expert takes (from the routing in the open record): a group none of whose experts got a row is not asked at all (a request that uses only some experts saves those hops)
    std::vector<char> idle(m, 0); MoeAct ma0; { const int K = cfg.topk, W = moe_fw(cfg), d0 = cfg.d; ma0.idx.resize((size_t)R * K); ma0.gate.resize((size_t)R * K);
      if (x.size() == (size_t)R * W * 4) { const float* rec = (const float*)x.data(); for (int r = 0; r < R; r++) { memcpy(&ma0.idx[(size_t)r * K], rec + (size_t)r * W + 3 * d0, K * 4); memcpy(&ma0.gate[(size_t)r * K], rec + (size_t)r * W + 3 * d0 + K, K * 4); }
        moe_rows_from(cfg, R, ma0); for (size_t i = 0; i < m; i++) { bool any = false; for (auto& sh_ : route[h + i].shards) { int gl = 0, gi = 0; shard_group(sh_, gl, gi); for (int ex = gi * cfg.egroup; ex < std::min(cfg.experts, (gi + 1) * cfg.egroup); ex++) if (!ma0.rows[ex].empty()) any = true; } idle[i] = !any; } } }
    for (size_t i = 0; i < m; i++) { for (auto& sh_ : route[h + i].shards) lists[i] += (lists[i].empty() ? "" : ",") + sh_; { std::lock_guard<std::mutex> lk(mu_); nodes[route[h + i].node].inflight++; } }
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < m; i++) if (idle[i]) { reps[i].ok = true; reps[i].line = "OK 0"; } else th.emplace_back([&, i] { const Seg& sg = route[h + i]; reps[i] = rpcm(sg.host, sg.port, "RUNY " + cfgs + " " + lists[i] + " " + std::to_string(R) + " " + std::to_string(epoch), &x, 1000, 15000); });
    for (auto& t : th) t.join();
    { std::lock_guard<std::mutex> lk(mu_); for (size_t i = 0; i < m; i++) nodes[route[h + i].node].inflight--; }
    for (size_t i = 0; i < m; i++) if (!reps[i].ok) { fseg = h + i; frep = reps[i]; return -1; }
    std::vector<MoePart> parts; const int d = cfg.d;
    for (size_t i = 0; i < m; i++) {   // each reply: its groups' outputs back to back, in the order of the list
      size_t need = 0; const float* y = (const float*)reps[i].payload.data();
      for (auto& sh_ : route[h + i].shards) { int gl = 0, gi = 0; shard_group(sh_, gl, gi); parts.push_back({gi * cfg.egroup, std::min(cfg.experts, (gi + 1) * cfg.egroup), nullptr}); }
      (void)need; (void)y; (void)d;
    }
    // the replies' sizes depend on the routing (which rows chose which expert): walk them with the same row lists the combine uses
    { MoeAct ma; const int K = cfg.topk, W = moe_fw(cfg); ma.idx.resize((size_t)R * K); ma.gate.resize((size_t)R * K);
      if (x.size() != (size_t)R * W * 4) { fseg = h; frep = net::Reply{}; frep.line = "ERR bad record"; return -1; }
      const float* rec = (const float*)x.data(); for (int r = 0; r < R; r++) { memcpy(&ma.idx[(size_t)r * K], rec + (size_t)r * W + 3 * d, K * 4); memcpy(&ma.gate[(size_t)r * K], rec + (size_t)r * W + 3 * d + K, K * 4); }
      moe_rows_from(cfg, R, ma); size_t pi = 0;
      for (size_t i = 0; i < m; i++) { size_t off = 0; const char* base = reps[i].payload.data();
        for (size_t k = 0; k < route[h + i].shards.size(); k++, pi++) { parts[pi].ys = (const float*)(base + off); for (int ex = parts[pi].e0; ex < parts[pi].e1; ex++) off += ma.rows[ex].size() * (size_t)d * 4; }
        if (off != reps[i].payload.size()) { fseg = h + i; frep = reps[i]; frep.ok = false; frep.line = "ERR bad expert outputs"; return -1; } } }
    std::string out((size_t)R * d * 4, '\0'); moe_fanout_combine(cfg, (const float*)x.data(), R, parts, (float*)out.data()); x = std::move(out);
    st_rpcs += (long)m; st_hop_us += (long)std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
    return (long)e - 1;
  }
  void run_group(std::vector<BReq*> g) {
    bool ok = false; try { ok = run_group_impl(g); } catch (...) { ok = false; }
    for (auto* r : g) { std::lock_guard<std::mutex> lk(r->m); r->ok = ok; r->done = true; r->cv.notify_one(); }
  }
  bool run_group_impl(std::vector<BReq*>& g) {
    std::vector<Seg> route; const long epoch = g[0]->s->epoch; { std::lock_guard<std::mutex> lk(mu_); route = g[0]->s->route; if (route.empty() || !route_valid_locked(route, epoch)) return false; for (auto* r : g) if (!r->s->route_ok || r->s->epoch != epoch) return false; }
    const int B = (int)g.size(); const std::string cfgs = cfg_str();
    std::string table((size_t)B * 16, '\0'), body; long prefills = 0, decodes = 0, total_rows = 0;
    for (int i = 0; i < B; i++) {
      const auto& win = *g[i]->win; const int W = (int)win.size(), pos = g[i]->pos; const bool prefill = (pos <= 0 || pos >= W); const int p0 = prefill ? 0 : pos, n = W - p0;
      uint64_t sid = g[i]->s->id; int32_t p32 = p0, n32 = n; memcpy(&table[(size_t)i * 16], &sid, 8); memcpy(&table[(size_t)i * 16 + 8], &p32, 4); memcpy(&table[(size_t)i * 16 + 12], &n32, 4);
      body.append((const char*)&win[p0], (size_t)n * sizeof(int)); (prefill ? prefills : decodes)++; total_rows += n;
    }
    for (size_t h = 0; h < route.size(); h++) {
      if (cfg.egroup > 0 && fanout_on() && h > 0 && is_group_seg(route[h]) && fanout_allowed() && body.size() == (size_t)total_rows * moe_fw(cfg) * 4) {   // the groups of a block, all at once
        size_t fs = 0; net::Reply fr; const long last = fanout_block(route, h, body, (int)total_rows, cfgs, epoch, fs, fr);
        if (last >= 0) { h = (size_t)last; continue; }
        const Seg& fsg = route[fs]; if (fr.line.rfind("ERR noepoch ", 0) == 0) { forget_epoch(fsg.node, fr.line.substr(12)); return false; }
        if (fr.line.rfind("ERR busy", 0) != 0 && fr.line.rfind("ERR nocache", 0) != 0) { std::lock_guard<std::mutex> lk(mu_); nodes[fsg.node].suspect = now() + 3.0; log("pipeline: experts of a batch failed on %s (%s) - re-routing", net::disp(fsg.node).c_str(), fr.line.c_str()); }
        return false;
      }
      const Seg& sg = route[h]; std::string list; for (auto& sh_ : sg.shards) list += (list.empty() ? "" : ",") + sh_;
      std::string payload = table + body;
      { std::lock_guard<std::mutex> lk(mu_); nodes[sg.node].inflight++; }
      auto t0 = std::chrono::steady_clock::now();
      auto r = rpcm(sg.host, sg.port, "RUNB " + cfgs + " " + list + " " + std::to_string(B) + " " + std::to_string(epoch), &payload, 1000, 15000);
      { std::lock_guard<std::mutex> lk(mu_); nodes[sg.node].inflight--; }
      if (!r.ok) {
        if (r.line.rfind("ERR noepoch ", 0) == 0) { forget_epoch(sg.node, r.line.substr(12)); return false; }
        if (r.line.rfind("ERR busy", 0) != 0 && r.line.rfind("ERR nocache", 0) != 0) { std::lock_guard<std::mutex> lk(mu_); nodes[sg.node].suspect = now() + 3.0; log("pipeline: batch [%s] failed on %s (%s)", list.c_str(), net::disp(sg.node).c_str(), r.line.c_str()); }
        return false;
      }
      st_rpcs++; st_hop_us += (long)std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count(); st_worker_us += atol(r.line.c_str() + 2);
      body = std::move(r.payload);
    }
    if (body.size() != (size_t)B * cfg.vocab * 4) return false;
    for (int i = 0; i < B; i++) { g[i]->logits->resize(cfg.vocab); memcpy(g[i]->logits->data(), body.data() + (size_t)i * cfg.vocab * 4, (size_t)cfg.vocab * 4); }
    st_batches++; st_batched_rows += B; st_prefills += prefills; st_decodes += decodes;
    return true;
  }

  // Robust single-session step: re-routing, recovery, backpressure.
  void infer_step_single(Session& s, const std::vector<int>& win, int pos, std::vector<float>& logits) {
    if (maintenance_) throw ServiceUnavailable("model update in progress; try again shortly");
    const int W = (int)win.size();
    const std::string cfgs = std::to_string(cfg.vocab) + " " + std::to_string(cfg.d) + " " + std::to_string(cfg.layers) + " " + std::to_string(cfg.heads) + " " + std::to_string(cfg.ctx) + " " + ffs(cfg);
    std::set<std::string> bad; int failures = 0, busy_n = 0; bool prefill = (pos <= 0 || pos >= W); bool busy = false; long planned_version = -1;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    for (;;) {
      { std::lock_guard<std::mutex> lk(mu_); std::string err;
        if (!s.route_ok || !route_valid_locked(s.route, s.epoch)) {
          release_route_locked(s);
          const long e = pick_epoch_locked(s.epoch);   // while training: the model keeps being served at a published version (a session keeps its own while it can)
          if (!plan_route_locked(bad, s.route, err, e)) throw std::runtime_error("pipeline unavailable: " + err);
          s.epoch = e; planned_version = e >= 0 ? q8::epoch_version(e) : model_version_locked(); if (s.version >= 0 && s.version != planned_version) s.moves++; s.version = planned_version;
          s.route_ok = true; for (auto& sg : s.route) { nodes[sg.node].sessions++; bool seen = false; for (auto& t : s.touched) if (t.node == sg.node) seen = true; if (!seen) s.touched.push_back(sg); }
          if (pos > 0) prefill = true;   // new route => its KV caches are cold
        } }
      if (planned_version >= 0) { req_version(s.id, planned_version); planned_version = -1; }
      const int p0 = prefill ? 0 : pos, n = W - p0;
      std::string x((const char*)&win[p0], (size_t)n * sizeof(int)), why; bool ok = true; busy = false;
      for (size_t h = 0; h < s.route.size() && ok; h++) {
        size_t hh = h; net::Reply r; bool fanned = false;
        if (cfg.egroup > 0 && fanout_on() && h > 0 && is_group_seg(s.route[h]) && fanout_allowed() && x.size() == (size_t)n * moe_fw(cfg) * 4) {   // the groups of a block, all at once
          size_t fs = 0; net::Reply fr; const long last = fanout_block(s.route, h, x, n, cfgs, s.epoch, fs, fr);
          if (last >= 0) { h = (size_t)last; continue; }
          hh = fs; r = fr; fanned = true;
        }
        const Seg& sg = s.route[hh]; std::string list; for (auto& sh_ : sg.shards) list += (list.empty() ? "" : ",") + sh_;
        if (!fanned) {
        { std::lock_guard<std::mutex> lk(mu_); nodes[sg.node].inflight++; }
        auto t0 = std::chrono::steady_clock::now();
        r = rpcm(sg.host, sg.port, "RUN " + std::to_string(s.id) + " " + std::to_string(p0) + " " + std::to_string(n) + " " + cfgs + " " + list + " " + std::to_string(s.epoch) + (s.allow.empty() ? "" : " " + s.allow), &x, 1000, 15000);
        { std::lock_guard<std::mutex> lk(mu_); nodes[sg.node].inflight--; }
        if (r.ok) { st_rpcs++; st_hop_us += (long)std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count(); long us = atol(r.line.c_str() + 2); st_worker_us += us;
                    long o = single_hop_us_.load(); single_hop_us_.store(o == 0 ? us : o + (us - o) / 8); x = std::move(r.payload); continue; }
        }
        ok = false; why = sg.node + ": " + r.line;
        if (r.line.rfind("ERR busy", 0) == 0) busy = true;           // capacity, not failure: wait and retry, do not blame the node
        else if (r.line.rfind("ERR noepoch ", 0) == 0) { forget_epoch(sg.node, r.line.substr(12)); std::lock_guard<std::mutex> lk(mu_); s.route_ok = false; }   // that node no longer holds the version: plan around it
        else if (r.line.rfind("ERR nocache", 0) != 0) {   // a real failure (not just a cold cache): avoid that node
          bad.insert(sg.node); { std::lock_guard<std::mutex> lk(mu_); nodes[sg.node].suspect = now() + 3.0; s.route_ok = false; }
          log("pipeline: [%s] failed on %s (%s) - re-routing", list.c_str(), net::disp(sg.node).c_str(), r.line.c_str());
        }
      }
      if (ok) {
        if (x.size() != (size_t)cfg.vocab * 4) throw std::runtime_error("bad logits payload");
        logits.resize(cfg.vocab); memcpy(logits.data(), x.data(), x.size()); (prefill ? st_prefills : st_decodes)++; return;
      }
      if (busy) {   // backpressure from a worker whose KV/RAM share is momentarily full
        st_busy++; if (std::chrono::steady_clock::now() > deadline) throw std::runtime_error("pipeline overloaded: " + why);
        std::this_thread::sleep_for(std::chrono::milliseconds(std::min(200, 10 * ++busy_n + (int)(s.id % 7)))); continue;
      }
      prefill = true; st_recoveries++;
      if (++failures > 8) throw std::runtime_error("pipeline failed repeatedly: " + why);
    }
  }

  Json trainer_list_locked() { Json a = Json::array(); for (auto& [id, pk] : trainers_) a.push(Json::object().set("node", id).set("label", net::disp(id)).set("pk", pk)); return a; }
  // /status lists at most SYNCZERO_STATUS_NODES nodes (default 300: dead ones first up to a third of it, then alive ones); the totals count them all. At 100,000 nodes the full list is 97 MB and takes 3 s to make while the
  // leader's state is locked (tests/bench_scale.cpp): a dashboard that polls every second must not ask for that. /status/full lists every node.
  static size_t status_nodes_cap() { const char* e = getenv("SYNCZERO_STATUS_NODES"); const long v = e ? atol(e) : 300; return v > 0 ? (size_t)v : 300; }
  Json status(bool full = false) {
    std::lock_guard<std::mutex> lk(mu_); const size_t ncap = status_nodes_cap(); size_t listed_alive = 0, listed_dead = 0;
    size_t total_quota = 0, model_bytes = 0; bool unlimited = false; int nalive = 0;
    Json nj = Json::array(), sj = Json::array(); bool any_lost = false, any_deg = false;
    size_t net_used = 0, net_ramq = 0, net_ramu = 0, net_fs_free = 0, net_fs_total = 0; int net_threads = 0; size_t net_hw = 0; std::set<std::string> machines, filesystems;
    for (auto& [nm, n] : nodes) {
      bool a = alive(n); if (a) { nalive++; if (n.quota) total_quota += n.quota; else unlimited = true;
        net_used += n.used; net_ramq += n.ram_quota; net_ramu += n.ram_weights + n.ram_kv; net_threads += n.threads;
        if (machines.insert(n.host).second) net_hw += n.cores;                                              // hardware threads: count each machine once
        if (filesystems.insert(n.host + "#" + std::to_string(n.fs_id)).second) { net_fs_free += n.fs_free; net_fs_total += n.fs_total; } }   // free space: each distinct filesystem once
      if (!full && nodes.size() > ncap) { if (a ? listed_alive >= ncap : listed_dead >= std::max<size_t>(1, ncap / 3)) continue; }   // (over the cap: not listed, but counted above)
      (a ? listed_alive : listed_dead)++;
      Json shs = Json::array(); for (auto& [s, v] : n.shards) shs.push(s);
      Json sts = Json::array(); for (auto& [s, vs] : n.sets) for (long v : vs) sts.push(s + "@" + std::to_string(v));   // published snapshot sets this node holds
      const geoip::Place gp = n.has_loc ? geoip::Place() : geoip::shared().get(n.host);
      nj.push(Json::object().set("name", nm).set("label", net::disp(nm)).set("address", n.host + ":" + std::to_string(n.port)).set("state", a ? "alive" : "dead").set("trainer", n.trainer).set("always_on", n.always_on).set("version", n.ver).set("availability", std::round(n.avail * 1000) / 1000).set("rtt_ms", rtt_json(n)).set("located", n.has_loc || gp.known).set("lat", n.has_loc ? n.lat : gp.lat).set("lon", n.has_loc ? n.lon : gp.lon).set("place", n.has_loc ? n.place : gp.name).set("place_auto", !n.has_loc && gp.known).set("address", n.host + ":" + std::to_string(n.port))
          .set("quota_bytes", n.quota).set("used_bytes", n.used).set("free_bytes", n.quota ? (long)n.quota - (long)n.used : -1L)
          .set("last_seen_s_ago", now() - n.last).set("history", ledger_node_json(nm)).set("shards", shs).set("snapshot_sets", sts)
          .set("ram_quota_bytes", n.ram_quota).set("ram_weights_bytes", n.ram_weights).set("ram_kv_bytes", n.ram_kv).set("ram_weight_capacity_bytes", n.ram_wcap).set("rss_bytes", n.rss)
          .set("hw_threads", (int)n.cores).set("load1", n.load1).set("fs_free_bytes", n.fs_free).set("fs_total_bytes", n.fs_total)
          .set("cache_hits", n.hits).set("cache_misses", n.misses).set("prefetch_loads", n.prefetched).set("evictions", n.evictions)
          .set("disk_read_bytes", n.read_bytes).set("disk_stall_ms", n.stall_ms).set("threads", n.threads).set("bench", n.bench).set("f32_version", (double)node_f32_(n)).set("int8_version", (double)node_q8_(n)).set("f32_at", (double)stamp_of(vt_f_, node_f32_(n))).set("int8_at", (double)stamp_of(vt_q_, node_q8_(n))).set("sessions", n.sessions).set("writes_24h_bytes", n.wr24).set("write_budget_bytes", n.wbudget).set("dashboard", n.api_port > 0 ? n.host + ":" + std::to_string(n.api_port) : std::string()));
    }
    for (auto& shard : shard_names(cfg)) {
      Sh& s = sh[shard]; model_bytes += shard_bytes(cfg, shard);
      Json copies = Json::array(); int fresh = 0, ncopies = 0;
      for (auto& [nm, n] : nodes) { auto it = n.shards.find(shard); if (it == n.shards.end()) continue; bool f = alive(n) && it->second >= s.version; fresh += f;
        if (full || copies.a.size() < 24) copies.push(Json::object().set("node", nm).set("label", net::disp(nm)).set("version", it->second).set("alive", alive(n)).set("fresh", f)); ncopies++; }   // (a shard held by thousands of nodes lists 24 of them; "copies_total" counts all)
      const char* h = !s.created ? "pending" : fresh >= R ? "ok" : fresh >= 1 ? "degraded" : "lost";
      any_lost |= (s.created && fresh == 0); any_deg |= (!s.created || fresh < R);
      sj.push(Json::object().set("name", shard).set("version", s.version).set("fresh_copies", fresh).set("health", h).set("copies_total", ncopies).set("copies", copies));
    }
    Json model = Json::object(); model.set("arch", cfg.arch ? "llama" : "classic").set("experts", cfg.experts).set("topk", cfg.topk).set("params", count_params(cfg)).set("bytes", model_bytes).set("layers", cfg.layers).set("d_model", cfg.d).set("version", model_version_locked());
    // what is being served: the live model, or (while a trainer keeps its state in RAM) the newest published version of it
    Json serving = Json::object(); serving.set("mode", maintenance_ ? "maintenance" : training_ ? "training" : "live").set("version", epoch_ >= 0 ? q8::epoch_version(epoch_) : model_version_locked()).set("precision", q8::is_epoch(epoch_) ? "int8" : "float32").set("float32", Json::object().set("version", (double)f_ver_).set("at", (double)f_at_)).set("int8_copy", Json::object().set("version", (double)q_ver_).set("at", (double)q_at_)).set("experts_subset", serve_experts_m_).set("parts", parts_json()).set("experts_profile", expert_summary_).set("int8_gate", Json::object().set("on", gate_on_).set("version", (double)gate_res_.version).set("ok", gate_res_.ok).set("f32_bpb", gate_res_.f32).set("int8_bpb", gate_res_.q8).set("gap", gate_res_.gap).set("at", (double)gate_res_.at)).set("int8", int8_).set("training", training_.load());
    Json cap = Json::object(); cap.set("total_quota_bytes_alive_nodes", total_quota).set("has_unlimited_nodes", unlimited).set("usable_model_bytes", total_quota / std::max(R, 1)).set("bytes_stored_at_full_replication", model_bytes * R);
    Json pipe = Json::object(), route = Json::array(); { std::set<std::string> none; std::vector<Seg> segs; std::string err; const bool ok = plan_route_locked(none, segs, err, epoch_); if (!ok) pipe.set("error", err);
      for (auto& seg : segs) { Json ss = Json::array(); for (auto& x : seg.shards) ss.push(x); route.push(Json::object().set("node", seg.node).set("label", net::disp(seg.node)).set("shards", ss)); }
      pipe.set("available", ok).set("hops", route.a.size()).set("route", route); }
    Json perf = Json::object(); long np = st_rpcs.load();
    perf.set("prefill_steps", st_prefills.load()).set("decode_steps", st_decodes.load()).set("recoveries", st_recoveries.load()).set("busy_retries", st_busy.load()).set("batching", batching_.load()).set("batching_engaged", batching_.load() && single_hop_us_.load() >= kBatchMinHopUs).set("single_hop_ms", single_hop_us_.load() / 1000.0).set("batches", st_batches.load()).set("avg_batch", st_batches.load() ? (double)st_batched_rows.load() / st_batches.load() : 0.0).set("hops_done", np).set("avg_hop_ms", np ? st_hop_us.load() / 1000.0 / np : 0.0).set("avg_worker_compute_ms", np ? st_worker_us.load() / 1000.0 / np : 0.0);
    Json cj = Json::object(); cj.set("vocab", cfg.vocab).set("d", cfg.d).set("layers", cfg.layers).set("heads", cfg.heads).set("ctx", cfg.ctx).set("ff", cfg.ff).set("arch", cfg.arch).set("kv_heads", cfg.kv_heads()).set("experts", cfg.experts).set("topk", cfg.topk).set("egroup", cfg.egroup);
    Json net = Json::object();
    net.set("nodes_alive", nalive).set("nodes_total", nodes.size()).set("nodes_listed", listed_alive + listed_dead).set("machines", machines.size()).set("threads_configured", net_threads).set("hw_threads_total", net_hw)
        .set("disk_quota_bytes", total_quota).set("disk_quota_unlimited_nodes", unlimited).set("disk_used_bytes", net_used)
        .set("ram_quota_bytes", net_ramq).set("ram_in_use_bytes", net_ramu)
        .set("machine_fs_free_bytes", net_fs_free).set("machine_fs_total_bytes", net_fs_total)
        .set("model_bytes", model_bytes).set("model_stored_bytes", model_bytes * (size_t)R).set("usable_model_bytes", total_quota / std::max(R, 1))
        .set("model_fill", total_quota ? (double)(model_bytes * (size_t)R) / total_quota : 0.0);
    Json mj = Json::object(); { std::error_code sec; const auto sp = std::filesystem::space(dir_, sec);
      mj.set("role", "master").set("tokenizer", tokenizer_json()).set("owner", owner_pk_.substr(0, 16)).set("numerics", numerics_).set("update", update_json()).set("trainers", trainer_list_locked()).set("term", (long)term_).set("swarm_id", swarm_id_).set("address", (http_adv_.empty() || http_adv_ == "0.0.0.0" ? host_ : http_adv_) + ":" + std::to_string(http_port_)).set("control_address", (ctl_adv_.empty() ? host_ : ctl_adv_) + ":" + std::to_string(port_)).set("control_port", port_).set("uptime_s", now() - started_).set("rss_bytes", os::rss_bytes())
        .set("hw_threads", (int)std::thread::hardware_concurrency()).set("load1", os::load_average()).set("state_dir", dir_).set("state_dir_fs_free_bytes", (size_t)(sec ? 0 : sp.available)); }
    Json reqs = Json::object(), ra = Json::array(), rr = Json::array();
    { std::lock_guard<std::mutex> lk2(rmu_); char idb[24]; double t = now();
      auto one = [&](const ReqInfo& r, bool done) { snprintf(idb, sizeof idb, "%08llx", (unsigned long long)(r.id & 0xffffffffull)); double secs = (done ? r.end : t) - r.start;
        Json j = Json::object(); j.set("id", std::string(idb)).set("version", r.version).set("moved", r.moves).set("prompt_tokens", r.prompt_tokens).set("new_tokens", r.new_tokens).set("seconds", secs).set("tok_per_s", secs > 0 ? r.new_tokens / secs : 0.0).set("error", r.error); return j; };
      for (auto& kv : active_reqs_) ra.push(one(kv.second, false));
      for (auto& r : recent_reqs_) rr.push(one(r, true)); }
    reqs.set("active", ra).set("recent", rr).set("idle_s", last_req_t_ > 0 ? now() - last_req_t_ : 1e9);   // idle_s: seconds since a request last started or ended (the trainer paces itself by it)
    Json tot = Json::object();   // totals and rates (the leader's own counts: they start with the swarm and survive a change of leader through the replicated state)
    { std::lock_guard<std::mutex> lt(totmu_); double w60 = 0; long r60 = 0; const double tn = now(); for (auto& e : served_hist_) if (tn - e.first <= 60) { w60 += e.second; r60++; }
      tot.set("trained_tokens", totals_.trained).set("served_prompt_tokens", totals_.served_prompt).set("served_new_tokens", totals_.served_new).set("requests", totals_.requests).set("serve_tok_s_60s", w60 / 60.0).set("requests_60s", r60); }
    Json aud = Json::object(); { Json dl = Json::array(); for (auto& d : distrust_) dl.push(net::disp(d)); aud.set("runs", audit_.runs).set("mismatches", audit_.mismatches).set("disputes", audit_.disputes).set("skipped", audit_.skipped).set("last", audit_.last).set("distrusted", dl).set("interval_s", audit_interval_s()); }
    Json tr = Json::object(); bool train_act = false;
    { std::lock_guard<std::mutex> lk2(trmu_); bool act = train_.active && now() - train_.updated < 60; train_act = act; Json h = Json::array(); for (double v : train_.hist) h.push(v);
      tr.set("active", act).set("trainer", train_.trainer.empty() ? trainer_id_ : train_.trainer).set("step", train_.step).set("steps", train_.steps).set("loss", train_.loss).set("gnorm", train_.gnorm).set("lr", train_.lr).set("tok_s", train_.tok_s).set("age_s", train_.updated ? now() - train_.updated : -1.0).set("history", h); }
    { std::lock_guard<std::mutex> lk2(tpmu_); Json th = Json::array(); for (double v : tput_) th.push(v); perf.set("tok_s_history", th).set("tok_s_now", tput_.empty() ? 0.0 : tput_.back()); }
    Json bj = Json::object();   // the TOKEN ACCOUNTS (src/accounts.hpp): what each participant has earned by helping to train, and spent
    { const auto snap = accounts_.snapshot(); Json rows = Json::array(); std::vector<std::pair<std::string, Account>> v(snap.begin(), snap.end()); std::sort(v.begin(), v.end(), [](const std::pair<std::string, Account>& a, const std::pair<std::string, Account>& b) { return a.second.earned > b.second.earned; });
      size_t nweb = 0; for (auto& [id, a] : v) if (a.kind == "web") nweb++; size_t shown = 0;
      for (auto& [id, a] : v) { if (a.kind == "web" && shown >= 20) continue; if (shown++ >= 60) break; rows.push(Json::object().set("id", id).set("label", a.kind == "node" ? net::disp(id) : id.substr(0, 12)).set("kind", a.kind).set("balance", std::round(a.balance)).set("earned", std::round(a.earned)).set("spent", std::round(a.spent)).set("packages", (double)a.packages).set("requests", (double)a.requests).set("refused", (double)a.refused)); }
      bj.set("mode", "accounts").set("earn_rate", policy_.earn_rate).set("prompt_cost", policy_.prompt_cost).set("accounts", (double)v.size()).set("web_accounts", (double)nweb).set("earned_total", std::round(accounts_.earned_total())).set("spent_total", std::round(accounts_.spent_total())).set("nodes", rows); }
    size_t data_total = 0; for (auto& d : data_) data_total += d.size;
    Json dj = Json::object(); dj.set("corpus", corpus_json_locked()).set("shards", data_.size()).set("bytes", data_total).set("copies_min", dstats_.min_copies).set("under_replicated", dstats_.under).set("lost", dstats_.lost).set("orphans", dstats_.orphans).set("heartbeats", (long)inv_hellos_.load()).set("full_lists", (long)inv_fulls_.load()).set("erasure_groups", groups_.size()).set("parity_bytes", dstats_.parity_bytes).set("rebuilding", dstats_.rebuilding);
    { size_t stored = 0; for (auto& [x, n] : nodes) if (alive(n)) for (auto& [dn, sz] : n.data) stored += sz; dj.set("stored_bytes", stored).set("cooling", cool_).set("cooling_running", cooling_.load()); if (!groups_.empty()) dj.set("erasure_k", groups_[0].k).set("erasure_m", groups_[0].m); }
    { Json srcs = Json::array(); for (auto& s : sources_) srcs.push(Json::parse(s)); dj.set("sources", srcs); }
    any_deg |= dstats_.under > 0 || dstats_.lost > 0;   // a corpus that is not fully replicated is a degraded swarm
    Json life = Json::object();   // the organism's state (docs/DESIGN.md, "A living model that hibernates"): awake when the whole model can be served; trainer = who trains it, and why not
    { int able = 0, running = 0; for (auto& [nm, n] : nodes) if (alive(n)) { if (n.trainer >= 1) able++; if (n.trainer >= 2) running++; }
      const bool awake = !any_lost; const char* tstate = train_act ? ((train_.trainer.empty() ? trainer_id_ : train_.trainer).rfind("auto-", 0) == 0 ? "auto" : "manual") : (intent_on_ ? "waiting" : "off");   // "auto": the swarm's own trainer; "manual": a dtrain somebody started
      std::string note;
      if (intent_on_ && !train_act) note = owner_pk_.empty() ? "this swarm has no owner key: nothing can run its trainer" : data_.empty() ? "the swarm holds no corpus yet (synczero data add FILE): training starts by itself as soon as there is one" : !awake ? "the model is not complete yet: it waits for more nodes" : able == 0 ? "no running node may run the trainer (the owner's key, or a node the owner allowed: synczero ctl trainer allow NODE): start one and training goes on" : "a node that may train is starting the trainer";
      Json seeds = Json::array(); { const auto names = shard_names(cfg); for (auto& [nm, n] : nodes) if (n.always_on) { size_t held = 0; for (auto& sn : names) if (n.shards.count(sn)) held++; seeds.push(Json::object().set("node", nm).set("label", net::disp(nm)).set("alive", alive(n)).set("shards", held).set("of", names.size())); } }
      life.set("state", awake ? "awake" : "waking").set("training", tstate).set("train_intent", intent_on_).set("train_args", intent_args_).set("trainer_nodes", able).set("trainers_running", running).set("note", note).set("repairs_pending", repairs_pending_.load()).set("always_on", seeds); }
    Json out = Json::object();
    out.set("life", life).set("data", dj).set("budget", bj).set("training", tr).set("requests", reqs).set("audit", aud).set("totals", tot).set("master", mj).set("network", net).set("config", cj).set("maintenance", maintenance_.load()).set("serving", serving).set("health", any_lost ? "red" : any_deg ? "yellow" : "green").set("replication", R).set("int8_every_h", int8_every_s_ / 3600.0).set("int8_snapshot_age_s", int8_snap_at_ > 0 ? now() - int8_snap_at_ : -1.0).set("replication_auto", rep_auto_).set("replication_now", rep_now_ > 0 ? rep_now_ : R).set("replication_auto_max", rep_auto_max_).set("nodes_alive", nalive).set("nodes_total", nodes.size())
        .set("model", model).set("capacity", cap).set("pipeline", pipe).set("perf", perf).set("nodes", nj).set("shards", sj);
    return out;
  }

 private:
};

// API backend that runs generation through the worker pipeline.
class DistBackend : public Backend {
 public:
  explicit DistBackend(Master& m) : m_(m) {}
  void generate(std::vector<int> toks, int max_new, float temp, int top_k, std::mt19937_64& rng, const std::function<bool(int)>& emit) override {
    if (toks.empty()) toks.push_back(10);
    auto ses = m_.begin_session(); ses.allow = m_.allow_for(toks); struct End { Master& m; Master::Session& s; ~End() { m.end_session(s); } } end{m_, ses};
    WindowState ws; std::vector<float> lg;   // same window policy as Model::generate => identical output
    m_.req_begin(ses.id, (int)toks.size()); struct Log { Master& m; uint64_t id; std::string err; ~Log() { m.req_end(id, err); } } rlog{m_, ses.id, ""};
    try {
    for (int n = 0; n < max_new; n++) {
      window_advance(ws, (int)toks.size(), m_.cfg.ctx);
      std::vector<int> win(toks.begin() + ws.start, toks.end());
      m_.infer_step(ses, win, ws.have, lg);
      ws.have = (int)win.size();
      int next = sample_logits(lg, temp, top_k, rng); toks.push_back(next);
      m_.req_progress(ses.id, n + 1);
      if (!emit(next)) break;
    }
    } catch (std::exception& e) { rlog.err = e.what(); throw; }
    g_served.version = ses.version; g_served.moved = ses.moves;
  }
  Json status() override { return m_.status(); }
  Json status_full() override { return m_.status(true); }
  const bpe::Tokenizer* tokenizer() override { return m_.tokenizer(); }
  Admission admit(const Headers& h, int prompt_tokens, int max_tokens) override { return m_.admit_request(h, prompt_tokens, max_tokens); }
  void settle(const Admission& a, int prompt_tokens, int new_tokens) override { m_.settle_request(a, prompt_tokens, new_tokens); }
  std::string ui() override { return dashboard_html(m_.status().dump()); }
  std::string metrics() override { return metrics::prometheus(m_.status()); }
  std::string describe() override { char b[160]; snprintf(b, sizeof b, "(distributed master, %zu params)", count_params(m_.cfg)); return b; }
  bool admin(const std::string& method, const std::string& path, const std::string& body, const Headers& headers, std::string& out, int& code) override {
    if (path.rfind("/admin/", 0) == 0 && !m_.owner_pk().empty()) {   // every change to the swarm is the owner's: a signed request, once - except the calls of a training run, which a node the owner allowed to train may sign too
      std::string why; const auto h = headers.find("x-swarm-owner"), ht = headers.find("x-swarm-trainer");
      const bool trainer_call = h == headers.end() && ht != headers.end();
      const bool good = trainer_call ? auth::verify_trainer(m_.trainer_pks(), ht->second, method, path, body, m_.nonces(), why)
                                     : auth::verify_admin(m_.owner_pk(), h == headers.end() ? "" : h->second, method, path, body, m_.nonces(), why);
      if (!good) {
        code = 401; out = Json::object().set("type", "error").set("error", Json::object().set("type", "authentication_error").set("message", why)).dump(); return true; }
    }
    if (method == "POST" && path == "/admin/data/place") { try { int cd = 200; out = m_.data_place((size_t)Json::parse(body).get("bytes").num(0), cd).dump(); code = cd; } catch (std::exception& e) { code = 400; out = std::string("{\"error\":\"") + e.what() + "\"}"; } return true; }
    if (method == "POST" && path == "/admin/data/commit") { try { int cd = 200; out = m_.data_commit(Json::parse(body), cd).dump(); code = cd; } catch (std::exception& e) { code = 400; out = std::string("{\"error\":\"") + e.what() + "\"}"; } return true; }
    if (method == "POST" && path == "/admin/data/cool") { try { const Json b = Json::parse(body); int cd = 200; out = m_.data_cool((int)b.get("k").num(10), (int)b.get("m").num(4), cd).dump(); code = cd; } catch (std::exception& e) { code = 400; out = std::string("{\"ok\":false,\"message\":\"") + e.what() + "\"}"; } return true; }
    if (method == "POST" && path == "/admin/data/clear") { out = m_.data_clear().dump(); return true; }
    if (method == "POST" && path == "/admin/data/source") { try { int cd = 200; out = m_.data_source(Json::parse(body), cd).dump(); code = cd; } catch (std::exception& e) { code = 400; out = std::string("{\"ok\":false,\"message\":\"") + e.what() + "\"}"; } return true; }
    if (method == "GET" && path == "/data/manifest") { out = m_.data_manifest(); return true; }
    if (method == "GET" && path == "/account") { auto it = headers.find("x-swarm-web"); if (it == headers.end()) { Json r; if (m_.account_via_node(headers, r)) { out = r.dump(); return true; } } if (it == headers.end() || !net::valid_web_id(it->second)) { code = 400; out = "{\"error\":\"send your account ID in the X-Swarm-Web header\"}"; return true; } Json r = Json::object(); r.set("id", it->second); Json q = Json::object(); q.set("id", "web:" + it->second); out = m_.account_get(q).dump(); return true; }
    if (method == "GET" && path == "/nodes/ledger") { out = m_.nodes_ledger(); return true; }
    if (method == "GET" && path == "/data/expertmap") { out = m_.expertmap(); return true; }
    if (method == "POST" && path == "/admin/update") { try { int cd = 200; out = m_.admin_update(body, cd).dump(); code = cd; } catch (std::exception& e) { code = 400; out = std::string("{\"ok\":false,\"message\":\"") + e.what() + "\"}"; } return true; }
    if (method == "GET" && path == "/update") { out = m_.update_package(); code = out.empty() ? 404 : 200; if (out.empty()) out = "{\"ok\":false,\"message\":\"no release in this swarm\"}"; return true; }
    if (method == "GET" && path == "/tokenizer") { out = m_.tokenizer_file(); code = out.empty() ? 404 : 200; if (out.empty()) out = "{\"ok\":false,\"message\":\"this swarm has no tokenizer: its model is byte-level\"}"; return true; }
    if (method == "POST" && path == "/data/holders") { try { out = m_.data_holders(Json::parse(body)); } catch (std::exception& e) { code = 400; out = std::string("{\"error\":\"") + e.what() + "\"}"; } return true; }
    if (method == "POST" && path == "/admin/int8hold") { out = m_.int8_hold() ? "{\"hold\":true}" : "{\"hold\":false}"; return true; }
    if (method == "POST" && path == "/admin/train") { try { m_.train_report(Json::parse(body)); out = "{}"; } catch (std::exception& e) { code = 400; out = std::string("{\"error\":\"") + e.what() + "\"}"; } return true; }
    if (method == "POST" && path == "/admin/maintenance") {
      try { bool on = Json::parse(body).get("on").b; std::string msg; bool ok = m_.set_maintenance(on, msg); if (!ok) code = 409; out = Json::object().set("ok", ok).set("message", msg).dump(); }
      catch (std::exception& e) { code = 400; out = std::string("{\"error\":\"") + e.what() + "\"}"; }
      return true;
    }
    if (method == "POST" && path == "/admin/budget") {   // the owner sets the fair-use policy (capacity, training reserve, burst, ramp, prompt cost)
      try { out = m_.set_budget(Json::parse(body)).dump(); } catch (std::exception& e) { code = 400; out = std::string("{\"error\":\"") + e.what() + "\"}"; }
      return true;
    }
    if (method == "POST" && path == "/admin/int8gate") { try { int c2 = 200; Json r = m_.set_gate(Json::parse(body), c2); code = c2; out = r.dump(); } catch (std::exception& e) { code = 400; out = std::string("{\"error\":\"") + e.what() + "\"}"; } return true; }
    if (method == "POST" && path == "/admin/credit") { try { out = m_.account_credit(Json::parse(body)).dump(); } catch (std::exception& e) { code = 400; out = std::string("{\"error\":\"") + e.what() + "\"}"; } return true; }
    if (method == "POST" && path == "/admin/spend") { try { out = m_.account_spend(Json::parse(body)).dump(); } catch (std::exception& e) { code = 400; out = std::string("{\"error\":\"") + e.what() + "\"}"; } return true; }
    if (method == "POST" && path == "/admin/account") { try { out = m_.account_get(Json::parse(body)).dump(); } catch (std::exception& e) { code = 400; out = std::string("{\"error\":\"") + e.what() + "\"}"; } return true; }
    if (method == "POST" && path == "/admin/corpus") { try { out = m_.corpus_set(Json::parse(body)).dump(); } catch (std::exception& e) { code = 400; out = std::string("{\"error\":\"") + e.what() + "\"}"; } return true; }
    if (method == "POST" && path == "/admin/partver") { try { out = m_.part_update(Json::parse(body)).dump(); } catch (std::exception& e) { code = 400; out = std::string("{\"error\":\"") + e.what() + "\"}"; } return true; }
    if (method == "POST" && path == "/admin/expertmap") { int c2 = 200; Json r = m_.set_expertmap(body, c2); code = c2; out = r.dump(); return true; }
    if (method == "POST" && path == "/admin/serve") { try { const Json b = Json::parse(body); if (b.get("int8").t == Json::Bool) m_.set_int8(b.get("int8").b); if (!b.get("every_h").is_null()) m_.set_int8_every(b.get("every_h").num()); if (!b.get("experts").is_null()) m_.set_serve_experts((int)b.get("experts").num()); out = Json::object().set("ok", true).set("int8", m_.int8_enabled()).set("every_h", m_.int8_every_h()).dump(); } catch (std::exception& e) { code = 400; out = std::string("{\"error\":\"") + e.what() + "\"}"; } return true; }
    if (method == "POST" && path == "/admin/experts") { out = m_.experts_load().dump(); return true; }
    if (method == "POST" && path == "/admin/cool") { try { const Json b = Json::parse(body); if (b.get("on").t == Json::Bool) m_.set_cool(b.get("on").b); out = Json::object().set("ok", true).set("on", m_.cool_enabled()).dump(); } catch (std::exception& e) { code = 400; out = std::string("{\"error\":\"") + e.what() + "\"}"; } return true; }
    if (method == "POST" && path == "/admin/forgive") { try { const bool had = m_.forgive(Json::parse(body).get("node").s); if (!had) code = 404; out = Json::object().set("ok", had).dump(); } catch (std::exception& e) { code = 400; out = std::string("{\"error\":\"") + e.what() + "\"}"; } return true; }
    if (method == "POST" && path == "/admin/unbind") {   // the owner frees a node ID from the key it is bound to (a node that lost its key file)
      try { const std::string id = Json::parse(body).get("node").s; const bool had = m_.unbind(id); if (!had) code = 404; out = Json::object().set("ok", had).dump(); } catch (std::exception& e) { code = 400; out = std::string("{\"error\":\"") + e.what() + "\"}"; }
      return true;
    }
    if (method == "POST" && path == "/admin/trainer") { try { int cd = 200; out = m_.set_trainer(Json::parse(body), cd).dump(); code = cd; } catch (std::exception& e) { code = 400; out = std::string("{\"error\":\"") + e.what() + "\"}"; } return true; }
    if (method == "POST" && path == "/admin/intent") { try { int cd = 200; out = m_.set_intent(Json::parse(body), cd).dump(); code = cd; } catch (std::exception& e) { code = 400; out = std::string("{\"error\":\"") + e.what() + "\"}"; } return true; }
    if (method == "POST" && path == "/admin/training") {
      try { Json bj = Json::parse(body); bool on = bj.get("on").b; std::string msg; const auto t0 = std::chrono::steady_clock::now(); bool ok = m_.set_training(on, msg, bj.get("trainer").s); if (!ok) code = 409; out = Json::object().set("ok", ok).set("message", msg).dump();
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); if (sec > 1.5) fprintf(stderr, "[master] training mode %s took %.1f s: %s\n", on ? "on" : "off", sec, msg.c_str()); }
      catch (std::exception& e) { code = 400; out = std::string("{\"error\":\"") + e.what() + "\"}"; }
      return true;
    }
    if (method == "POST" && path == "/admin/grow") {
      try { Json b = Json::parse(body); std::string msg; bool ok = m_.grow((int)b.get("add_layers").num(0), (int)b.get("ff").num(0), (uint64_t)b.get("seed").num(1), msg, (int)b.get("widen").num(0), (int)b.get("experts").num(0), (int)b.get("topk").num(2), (int)b.get("egroup").num(0), (int)b.get("split").num(-1)); if (!ok) code = 409; out = Json::object().set("ok", ok).set("message", msg).dump(); }
      catch (std::exception& e) { code = 400; out = std::string("{\"error\":\"") + e.what() + "\"}"; }
      return true;
    }
    if (method != "POST" || path != "/admin/replication") return false;
    try { const Json bj = Json::parse(body);
      if (bj.get("auto").t == Json::Bool) { m_.set_replication_auto(bj.get("auto").b, (int)bj.get("max").num(0)); out = Json::object().set("replication_auto", m_.replication_auto()).set("max", m_.replication_auto_max()).dump(); return true; }
      int r = (int)bj.get("replication").num(0);
      if (r < 1 || r > 16) { code = 400; out = "{\"error\":\"replication must be 1..16\"}"; return true; }
      m_.set_replication(r); out = Json::object().set("replication", r).dump();
    } catch (std::exception& e) { code = 400; out = std::string("{\"error\":\"") + e.what() + "\"}"; }
    return true;
  }
 private:
  Master& m_;
};

}  // namespace swarm
