// Worker node. Two storage tiers, each with its own byte quota:
//   DISK (--quota, default 8 GB): the shard files in <dir>/shards (the complete set this node holds)
//   RAM  (--ram,   default 1 GB): shard weights resident for compute (ShardCache, evicted/prefetched
//         under that budget) + per-session KV caches. 3/4 of the RAM quota (minus a small scratch
//         reserve) is for weights, 1/4 for KV caches.
// It heartbeats (HELLO + shard inventory + tier stats) to the master every second.
// Commands: PING | INIT | GET | PUT | FETCH | DROP | RUN | END
//   RUN <sid> <pos> <n> <cfg..> <shard,shard,..> : run a chain of shards on n new positions starting
//   at position `pos` of session `sid`, using/extending that session's KV cache for these layers.
//   pos=0 (re)starts the session; a pos beyond what this node has cached answers "ERR nocache <len>".
//   First shard "emb": payload = n int32 tokens, else n*d floats. Last shard "head": reply = logits
//   of the last position, else n*d floats.
#pragma once
#include "os.hpp"
#include "geoip.hpp"
#include <fcntl.h>
#include <malloc.h>
#include <signal.h>
#include <sys/stat.h>
#ifdef __linux__
#include <sys/sysmacros.h>   // (to find out what kind of disk a directory is on)
#include <sys/vfs.h>         // (and whether it is RAM)
#endif
#include <unistd.h>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <algorithm>
#include <map>
#include <numeric>
#include <set>
#include <tuple>
#include <memory>
#include <random>
#include <mutex>
#include <sstream>
#include <thread>
#include "beacon.hpp"
#include "auth.hpp"
#include "crypto.hpp"
#include "data.hpp"
#include "gemm.hpp"
#include "gateway.hpp"
#include "grow.hpp"
#include "intent.hpp"
#include "seeds.hpp"
#include "seedup.hpp"
#include "islands.hpp"
#include "json.hpp"
#include "signals.hpp"
#include "net.hpp"
#include "erasure.hpp"
#include "bpe.hpp"
#include "numerics.hpp"
#include "ramtier.hpp"
#include "formats.hpp"
#include "logrotate.hpp"
#include "upnp.hpp"
#include "relay.hpp"
#include "shards.hpp"
#include "places.hpp"
#include "update.hpp"

namespace swarm {
namespace fs = std::filesystem;

struct WorkerOpts {
  // name empty: the worker's identity is a random 128-bit ID, generated on the first start and kept in <dir>/worker.id.
  // host empty: detected (the address this machine uses to reach the master); advertise: what to tell the master instead (NAT, containers).
  // port 0: the OS picks a free one. nice: scheduling priority (higher = politer to whatever else runs on the machine).
  // relay: HOST:PORT of a node with a public address that carries this node's traffic (src/relay.hpp): the node is then known by r!HOST!PORT!<its key>, dials out only, and is never a leader.
  // no_inbound: refuse every direct connection (what a firewall or a NAT does; for tests - and for a node that wants to be reached through its relay only).
  std::string name, dir, host, advertise, relay, relay_key, master_host = "127.0.0.1";
  int port = 0, master_port = net::default_ctl_port(), threads = 1, nice = 0;
  int api_port = 0; std::string api_host; bool api_admin = false;   // the dashboard and API of the swarm on THIS node (a gateway that follows the leader): api_port 0 = a free port, remembered in the data dir; -1 = off. api_host: where it listens (default: where the worker itself listens)
  bool no_inbound = false;
  int http_map = 0;   // the leader's API port (--http-port): forwarded too when the node asks the router; from the internet it serves only what other nodes need (net::api_public_ok)
  bool upnp_force = false;   // --upnp: ask even when nothing says the node is meant to be reached from outside
  bool upnp = false;   // ask the router to forward this node's port (UPnP / NAT-PMP, src/upnp.hpp)
  double expert_profile_every_h = 24;   // on the seed, a swarm that has experts: every this many hours `synczero experts profile --post` says what each expert is expert in (the dashboard shows it, islands train experts on their chunks, the trainer splits an overloaded expert; 0 = never)
  double int8_gate_every_h = 24;   // the int8 quality gate on the seed (the node that holds the owner key): every this many hours it measures the int8 copy against the float32 model (--int8-gate-every; 0 = never)
  bool feed = false; std::string feed_python, feed_piece = "64M", feed_cap;   // feed_cap: the most text the swarm may hold (--feed-cap SIZE; "off" = no limit; empty = a fifth of the disk the nodes give, divided by the copies)   // the seed feeds the swarm's corpus by itself (scripts/corpus_feed.py in the background; --feed, --feed-python, --feed-piece)
  int helper_port = 7300;   // the browser-helper door (src/webdoor.hpp) on the node that holds the owner key: 0 = none (--helper-port); the page files are web/ next to the program
  std::string backup_dir; double backup_every_h = 24; int backup_keep = 3; bool backup_corpus = false;   // scheduled backups (--backup-dir DRIVE[,DRIVE...] --backup-every HOURS --backup-keep N --backup-corpus): only on the node that holds the owner key
  bool always_on = false;   // this node runs around the clock (--always-on): the swarm keeps one copy of every shard on such a node - with one of them, the whole model (docs/DESIGN.md, "Where the whole model lives")
  bool autoupdate = true;   // install the owner's newer releases by itself (--no-autoupdate; SYNCZERO_AUTOUPDATE=off)
  std::string location;     // where this node says it is: LAT,LON[,NAME] (--location); coordinates are rounded to 0.1 degree (about 11 km)
  bool eligible = true;   // may this node be elected master? (--no-master turns it off, e.g. for a laptop)
  int ctl_port = 0;   // the port the leader role listens on if this node leads (0: the OS picks one; a node that others reach through a router needs a fixed one: --control-port)
  bool lead_now = false; std::string http_hint;   // this node has just CREATED the swarm (worker --new): it starts the master role at once, as the first leader (http_hint: the API port to try)
  std::string ram_dir;    // where the working state of shards being trained lives; empty = /dev/shm/synczero-<hash of the data directory> (must be RAM)
  long long write_budget = -1;   // bytes per rolling 24 h this worker may write to its disk for DEFERRABLE writes (periodic snapshots); -1 = by media type (SSD 50 GB, HDD 500 GB), 0 = unlimited
  int ram_idle_s = 600;   // no training for this long: write the RAM state to disk and go back to ordinary files (0 = never)
  size_t disk_quota = 0, ram_quota = 0;   // bytes; 0 = unlimited
  double kv_frac = 0.5;   // KV caches may use at most this share of the RAM quota
  ShardCache::Policy policy = ShardCache::Policy::Scan; bool prefetch = false;   // look-ahead prefetch: opt-in (see README: no gain when IO-bound)
};

class Worker {
 public:
  explicit Worker(WorkerOpts o)
      : o_(std::move(o)), reserve_(o_.ram_quota ? std::min<size_t>(64u << 20, o_.ram_quota / 8) : 0), kv_max_(o_.ram_quota ? (size_t)(o_.ram_quota * o_.kv_frac) : 0),
        cache_([this](const std::string& s) { return cache_path(s); }, [this] { return weight_cap(); }, o_.policy, o_.prefetch) {}

  void run() {
    // MEMORY THAT COMES BACK. By default glibc gives every thread its own arena and raises its thresholds as the process frees big blocks, so after a training step
    // everything the step used stays in the arenas for good - and malloc_trim cannot return the top of an arena that is not the main one. Measured on a node whose shards
    // are 28 MB: ~200 MB resident for ever, of which 0.7 MB was in use. With ONE arena (the main one: its top is trimmed by malloc_trim) an idle node is back to its
    // 6 MB, the peak during training is a third of what it was, and neither training nor serving is slower (docs/DESIGN.md, "Space"). SYNCZERO_MALLOC=default: glibc's own.
    if (!getenv("SYNCZERO_MALLOC")) os::limit_malloc_arenas();
    install_stop_handler();   // (before any thread of the node exists)
    fs::create_directories(o_.dir + "/shards"); fs::create_directories(o_.dir + "/data");
    lock_dir(); identity(); node_identity(); init_update();
    { std::string ferr; if (!formats::prepare_node_dir(o_.dir, update::running_version(), ferr)) { fprintf(stderr, "[worker] %s\n", ferr.c_str()); fflush(stderr); exit(3); } }   // (after init_update: a program that cannot use the directory is rolled back, by the probation, after three starts)
    os::set_nice(o_.nice);   // this thread and every thread started from now on
    for (auto& e : fs::directory_iterator(o_.dir + "/shards")) if (e.path().extension() == ".tmp" || e.path().extension() == ".next") fs::remove(e.path());   // half-written files and staged (uncommitted) updates
    for (auto& e : fs::directory_iterator(o_.dir + "/data")) if (e.path().extension() == ".tmp") fs::remove(e.path());
    ram_rebuild(); last_train_ = now_s();
    std::string listen_host = o_.host;
    if (o_.host.empty()) {   // automatic: listen on what can reach the master, advertise the address the OS uses towards it
      std::string mine = net::local_address_towards(o_.master_host, o_.master_port); if (mine.empty()) mine = "127.0.0.1";
      listen_host = mine.rfind("127.", 0) == 0 ? "127.0.0.1" : "0.0.0.0"; o_.host = mine;
    }
    if (!o_.advertise.empty()) { o_.host = o_.advertise; listen_host = "0.0.0.0"; os::set_env("SYNCZERO_SELF_ADDR", o_.advertise.c_str()); { const std::string f = net::self_addr_file(); if (!f.empty()) { std::error_code e0; fs::create_directories(fs::path(f).parent_path(), e0); std::ofstream(f) << o_.advertise << "\n"; } } }   // (an advertised node is meant to be reached from outside: every interface; and it reaches its own address directly)
    int ls = net::listen_on(listen_host, o_.port);
    if (ls < 0) { perror("worker listen"); exit(1); }
    o_.port = net::bound_port(ls);
    // THE ROUTER FIRST (src/upnp.hpp): a node that is meant to be reached from outside (--advertise, --relay / --join, or --upnp) first asks the router to forward its port. If that works, it is reached directly at the
    // router's address and does not need the relay; if not, it goes on as before (through the relay it was given, or at the address the owner gave). On by default; --no-upnp / SYNCZERO_NO_UPNP turn it off.
    if (o_.upnp && !o_.no_inbound) try_forwarding();
    std::string relay_host; int relay_port = 0; std::vector<std::pair<std::string, int>> relays;   // --relay HOST:PORT[,HOST:PORT...]: the node registers with every one and tells the swarm the address through the first that works
    if (!o_.relay.empty()) {   // reached through a relay: the address is the relay's and this node's key
      std::string cur; for (size_t i = 0; i <= o_.relay.size(); i++) { if (i == o_.relay.size() || o_.relay[i] == ',') { if (!cur.empty()) {
          const size_t cp = cur.rfind(':'); const std::string h = cp == std::string::npos ? "" : cur.substr(0, cp); const int pt = cp == std::string::npos ? 0 : atoi(cur.c_str() + cp + 1);
          if (h.empty() || pt <= 0 || pt > 65535 || h.find('!') != std::string::npos) { fprintf(stderr, "--relay: expected HOST:PORT[,HOST:PORT...], got '%s'\n", cur.c_str()); exit(2); }
          relays.push_back({h, pt}); } cur.clear(); } else cur += o_.relay[i]; }
      if (relays.empty()) { fprintf(stderr, "--relay: expected HOST:PORT, got '%s'\n", o_.relay.c_str()); exit(2); }
      relay_host = relays[0].first; relay_port = relays[0].second;
      o_.host = net::relay_address(relay_host, relay_port, crypto::hex(node_key_.pk, 32)); o_.eligible = false;   // (a node nobody can reach directly cannot lead)
    }
    init_election(); init_write_budget(); measure_speed(); supervise_trainer(); supervise_door(); supervise_int8_gate(); supervise_expert_profile(); supervise_peers(); supervise_corpus_feed(); supervise_backups();
    printf("[worker %s] %s:%d dir=%s | disk quota %s | RAM quota %s (dynamic split: KV <= %s, weights get the rest minus a %s reserve) policy=%s prefetch=%s threads=%d\n", net::disp(o_.name).c_str(), o_.host.c_str(), o_.port, o_.dir.c_str(),
           fmt(o_.disk_quota).c_str(), fmt(o_.ram_quota).c_str(), fmt(kv_max_).c_str(), fmt(reserve_).c_str(), o_.policy == ShardCache::Policy::Scan ? "scan" : "lru", o_.prefetch ? "on" : "off", o_.threads);
    if (o_.api_port >= 0) {   // EVERY node shows the dashboard and answers the API: a gateway that forwards to the swarm's current leader (so it is the same everywhere and survives a failover)
      gw_ = std::make_unique<Gateway>([this](bool) { std::lock_guard<std::mutex> lk(lmu_); return leader_http_; }, o_.api_admin, [this](const std::string& conn) { return node_assertion(conn); });
      const std::string api_host = o_.api_host.empty() ? listen_host : o_.api_host;   // reachable where the worker is: on the network when it listens there, on this machine otherwise
      int want = o_.api_port; if (want == 0) { std::ifstream pf(o_.dir + "/api.port"); int p = 0; if (pf >> p && p > 0 && p < 65536) want = p; }   // the port of last time, if it is free: bookmarks keep working
      std::thread([this, api_host, want] { if (gw_->run(api_host, want)) return; if (want == 0 || !gw_->run(api_host, 0)) fprintf(stderr, "[worker] cannot open the API gateway on %s\n", api_host.c_str()); }).detach();
      for (int i = 0; i < 40 && gw_->port() == 0; i++) std::this_thread::sleep_for(std::chrono::milliseconds(50));
      api_bound_ = gw_->port(); if (o_.api_port == 0 && api_bound_ > 0) { std::ofstream pf(o_.dir + "/api.port"); pf << api_bound_.load() << "\n"; }
      const std::string shown = api_host == "0.0.0.0" ? o_.host : api_host;
      printf("[worker %s] API gateway on http://%s:%d (dashboard at /ui; follows the swarm's leader%s)\n", net::disp(o_.name).c_str(), shown.c_str(), api_bound_.load(), o_.api_admin ? "; admin endpoints allowed" : "");
    }
    if (o_.lead_now) {   // this node CREATED the swarm: it leads it from the start (term 1), like an elected node would, and takes part as a worker like every other node
      unsigned long term; { std::lock_guard<std::mutex> lk(lmu_); term = ++cur_term_; voted_for_ = o_.name; persist_election(); }
      become_leader(term, std::vector<Peer>());
    }
    printf("[worker %s] write budget: %s per 24 h for deferrable writes (periodic snapshots); the data directory is on %s storage\n", net::disp(o_.name).c_str(), write_budget_ ? fmt(write_budget_).c_str() : "unlimited", media_.c_str());
    fflush(stdout);
    std::thread([this] { for (;;) { hello(); update_tick(); ping_one_peer(); maybe_elect(); check_rival(); ram_settle(); writes_save(); expire_sessions(120.0); snap_gc_pending(); trim_idle(); if (++hk_tick % 60 == 1) housekeeping(); if (hk_tick % 2 == 0) q8_tick(); std::this_thread::sleep_for(std::chrono::seconds(1)); } }).detach();
    if (!relays.empty()) {
      for (auto& [h, pt] : relays) { agents_.push_back(std::make_unique<relay::Agent>(h, pt, [this](int fd) { handle(fd); }, o_.relay_key)); agents_.back()->start(); }
      printf("[worker %s] reached through the relay %s:%d, as %s%s\n", net::disp(o_.name).c_str(), relay_host.c_str(), relay_port, o_.host.c_str(), relays.size() > 1 ? (" (and " + std::to_string(relays.size() - 1) + " more to fall back on)").c_str() : ""); fflush(stdout);
      if (relays.size() > 1) relay_failover(relays);
    }
    for (;;) { int c = accept(ls, nullptr, nullptr); if (c >= 0 && o_.no_inbound) { ::close(c); continue; } if (c >= 0) std::thread([this, c] { try { handle(c); } catch (std::exception& e) { fprintf(stderr, "worker: %s\n", e.what()); } }).detach(); }
  }

 private:
  struct Sess { std::mutex m; std::vector<KVLayer> layers; double last = 0; size_t bytes = 0; long epoch = -1; };   // epoch: the model version its KV caches belong to (-1: the live model)
  WorkerOpts o_; size_t reserve_, kv_max_; ShardCache cache_;
  std::unique_ptr<upnp::Forwarder> fwd_; bool forwarded_ = false;
  static upnp::Options upnp_options() {   // (tests: SYNCZERO_UPNP_SSDP=HOST:PORT and SYNCZERO_UPNP_NATPMP=HOST:PORT point at fake gateways)
    upnp::Options o; if (const char* e = getenv("SYNCZERO_UPNP_SSDP")) { const std::string v = e; const size_t c = v.rfind(':'); if (c != std::string::npos) { o.ssdp_host = v.substr(0, c); o.ssdp_port = atoi(v.c_str() + c + 1); } }
    if (const char* e = getenv("SYNCZERO_UPNP_NATPMP")) { const std::string v = e; const size_t c = v.rfind(':'); if (c != std::string::npos) { o.natpmp_gateway = v.substr(0, c); o.natpmp_port = atoi(v.c_str() + c + 1); } }
    if (const char* e = getenv("SYNCZERO_UPNP_LOCAL_IP")) o.local_ip = e; return o; }
  void try_forwarding() {
    auto loop = [](const std::string& h) { return h.rfind("127.", 0) == 0 || h == "localhost"; };
    const bool hooked = getenv("SYNCZERO_UPNP_SSDP") || getenv("SYNCZERO_UPNP_NATPMP");
    const std::string target = !o_.advertise.empty() ? o_.advertise : (o_.relay.empty() ? std::string() : o_.relay.substr(0, o_.relay.rfind(':')));
    if (!hooked && ((target.empty() && !o_.upnp_force) || (!target.empty() && loop(target)))) return;   // (not meant to be reached from outside, or a test swarm on this machine: the router is left alone)
    const upnp::Result r = upnp::map_port(o_.port, o_.port, 3600, upnp_options());
    if (!r.ok) { fprintf(stderr, "[worker %s] the router was not asked to forward port %d (%s)\n", net::disp(o_.name).c_str(), o_.port, r.why.c_str()); fflush(stderr); return; }
    forwarded_ = true; fprintf(stderr, "[worker %s] the router forwards port %d (%s): this node is reachable at %s:%d%s\n", net::disp(o_.name).c_str(), o_.port, r.method.c_str(), r.external_ip.c_str(), r.external_port, o_.relay.empty() ? "" : " - no relay needed"); fflush(stderr);
    if (o_.advertise.empty() && !r.external_ip.empty()) { o_.advertise = r.external_ip; o_.host = r.external_ip; os::set_env("SYNCZERO_SELF_ADDR", r.external_ip.c_str()); { const std::string f = net::self_addr_file(); if (!f.empty()) { std::error_code e0; fs::create_directories(fs::path(f).parent_path(), e0); std::ofstream(f) << r.external_ip << "\n"; } } }
    o_.relay.clear();   // reached directly now
    std::vector<int> ports = {o_.port}; if (o_.ctl_port > 0) ports.push_back(o_.ctl_port); if (o_.http_map > 0) ports.push_back(o_.http_map);
    const std::string me = net::disp(o_.name); fwd_ = std::make_unique<upnp::Forwarder>(upnp_options()); fwd_->start(ports, [me](const std::string& m) { fprintf(stderr, "[worker %s] %s\n", me.c_str(), m.c_str()); fflush(stderr); });
  }
  std::mutex hmu_; std::string host_now() { std::lock_guard<std::mutex> lk(hmu_); return o_.host; }
  // Several relays: the node is registered with all of them; its address names one. When that relay stops answering (no registration for ~10 s) and another one holds the node's registration, the address becomes the
  // other's: the next heartbeat (a second later) tells everybody, and callers that dial the new address are served by the relay that is up.
  void relay_failover(std::vector<std::pair<std::string, int>> relays) {
    std::thread([this, relays] {
      size_t cur = 0; int bad = 0; const std::string key = crypto::hex(node_key_.pk, 32);
      for (;;) {
        std::this_thread::sleep_for(std::chrono::seconds(3)); { std::lock_guard<std::mutex> lk(trmu_); if (shutting_down_) return; }
        if (agents_[cur]->registered()) { bad = 0; continue; } if (++bad < 3) continue;
        for (size_t i = 0; i < agents_.size(); i++) if (i != cur && agents_[i]->registered()) {
          { std::lock_guard<std::mutex> lk(hmu_); o_.host = net::relay_address(relays[i].first, relays[i].second, key); }
          fprintf(stderr, "[worker %s] the relay %s:%d does not answer: this node is now reached through %s:%d\n", net::disp(o_.name).c_str(), relays[cur].first.c_str(), relays[cur].second, relays[i].first.c_str(), relays[i].second); fflush(stderr);
          cur = i; bad = 0; break; }
      }
    }).detach();
  }
  relay::Hub hub_; std::vector<std::unique_ptr<relay::Agent>> agents_;   // hub_: this node as a relay for others (any node can be one); agent_: this node's own registration with its relay
  std::mutex mu_;   // disk operations
  std::map<uint64_t, std::shared_ptr<Sess>> sess_; std::mutex smu_; std::atomic<size_t> kv_bytes_{0};

  // ---- leader election (docs/DESIGN.md, "Without a central master") --------------------------------------------------------------------
  // The master is a role, not a machine. Every heartbeat reply tells a follower who leads, who else is in the swarm and the master's small durable
  // state, which is replicated into <dir>/master-state. If the leader stays silent, an eligible node stands for election: one vote per node per
  // term, a majority wins, a candidate whose copy of the state is behind cannot win. The winner starts the master role as a child process
  // (`synczero master --term N`) that dies with this one. A master that hears of a newer term steps down; workers refuse commands of an older term.
  std::mutex lmu_;
  std::string leader_host_, leader_http_, swarm_id_, voted_for_, owner_pk_; int leader_port_ = 0;   // owner_pk_: the swarm's owner (hex public key) from the replicated state; "" = an open swarm
  auth::LeaseCache leases_; std::set<std::string> trainers_;   // trainers_: public keys of the nodes the owner allowed to train (replicated state; guarded by lmu_ like owner_pk_)
  int state_format_seen_ = 1;   // the format of the swarm's state (the first line of the replicated copy): a program that reads an older one does not lead it
  std::string data_needs() { std::ifstream f(state_dir() + "/master.txt"); std::string txt; std::getline(f, txt); const int sf = formats::state_format_of(txt + "\n"); int nf = formats::read_node_format(o_.dir); if (nf < 1) nf = 1; return "state=" + std::to_string(sf) + " node=" + std::to_string(nf); }   // what a release must be able to read
  void read_keys(const std::string& state) {
    state_format_seen_ = formats::state_format_of(state);   // owner and trainers from a copy of the replicated state (the caller holds lmu_, or nobody else runs yet)
    std::istringstream st(state); std::string ln; std::set<std::string> tr; std::string own; update::Manifest um;
    while (std::getline(st, ln)) { std::istringstream ls(ln); std::string k; if (!(ls >> k)) continue; if (k == "owner") ls >> own; else if (k == "trainer") { std::string id, pk; if ((ls >> id >> pk) && pk.size() == 64) tr.insert(pk); } else if (k == "update") update::Manifest::parse_line(ln, um); }
    if (tr != trainers_) leases_.clear();   // (a permission was given or taken back: no lease that was checked before may stand)
    owner_pk_ = own; trainers_ = tr;
    if (um.sig != upd_.sig) { upd_ = um; upd_staged_ = !um.empty() && fs::exists(stage_file(um)); }   // (a new release: its package is fetched again unless it is here already)
  }
  // The swarm's tokenizer (src/bpe.hpp): the leader advertises its hash with every heartbeat reply; a node that does not have it fetches it (GET /tokenizer), keeps it as a file next to the
  // replicated state - so that a node that becomes leader has it - and uses it to turn the byte windows of the corpus into tokens. "-": a byte-level swarm. (Guarded by lmu_.)
  std::shared_ptr<const bpe::Tokenizer> tok_; std::string tok_hash_ = "-", adv_tok_ = "-"; double tok_try_ = 0;
  void load_tokenizer_file() {
    std::ifstream f(state_dir() + "/tokenizer.bpe", std::ios::binary); std::string txt((std::istreambuf_iterator<char>(f)), {}); auto t = std::make_shared<bpe::Tokenizer>();
    if (f && bpe::Tokenizer::parse(txt, *t)) { std::lock_guard<std::mutex> lk(lmu_); tok_ = t; tok_hash_ = t->hash().substr(0, 16); }
  }
  void sync_tokenizer() {
    std::string want, http; { std::lock_guard<std::mutex> lk(lmu_); if (adv_tok_ == "-" || adv_tok_ == tok_hash_ || now_s() - tok_try_ < 3.0) return; want = adv_tok_; http = leader_http_; tok_try_ = now_s(); }
    try {
      const std::string txt = net::http_call(http, "GET", "/tokenizer"); auto t = std::make_shared<bpe::Tokenizer>();
      if (!bpe::Tokenizer::parse(txt, *t) || t->hash().compare(0, 16, want) != 0) return;
      fs::create_directories(state_dir()); { std::ofstream f(state_dir() + "/tokenizer.bpe.tmp", std::ios::binary); f << txt; } os::rename(state_dir() + "/tokenizer.bpe.tmp", state_dir() + "/tokenizer.bpe");
      std::lock_guard<std::mutex> lk(lmu_); tok_ = t; tok_hash_ = want; fprintf(stderr, "[worker %s] got the swarm's tokenizer (%d symbols)\n", net::disp(o_.name).c_str(), t->vocab());
    } catch (std::exception&) {}
  }
  unsigned long cur_term_ = 0, leader_term_ = 0, seq_ = 0;   // highest term I took part in / term of the leader I follow / version of my copy of the state
  double last_ok_ = 0, elect_wait_ = 0, last_look_ = 0;
  struct Peer { std::string id, host; int port = 0; bool elig = true, alive = true; };
  std::vector<Peer> roster_; pid_t child_ = -1; unsigned long child_term_ = 0;
  // How far away are the other nodes? One peer is asked PING every second (round robin); the time a request took, smoothed, goes to the leader with the heartbeat (rtt/<peer> <microseconds>): the planner keeps a chain of
  // hops short in TIME with it, the dashboard draws it. (A new connection's whole cost is in it: the secure channel's handshake included - which is what a request to that peer costs.)
  std::mutex rttmu_; std::map<std::string, double> rtt_us_; size_t rtt_next_ = 0;
  void ping_one_peer() {
    std::vector<Peer> ps; { std::lock_guard<std::mutex> lk(lmu_); for (auto& p : roster_) if (p.id != o_.name && p.alive) ps.push_back(p); }
    if (ps.empty()) return; Peer p = ps[rtt_next_++ % ps.size()];
    const auto t0 = std::chrono::steady_clock::now(); auto r = net::rpc(p.host, p.port, "PING", nullptr, 500, 1000); if (!r.ok) return;
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    std::lock_guard<std::mutex> lk(rttmu_); double& e = rtt_us_[p.id]; e = e > 0 ? 0.7 * e + 0.3 * us : us;
  }

  std::string state_dir() const { return o_.dir + "/master-state"; }
  void persist_election() { const std::string t = o_.dir + "/election.txt"; { std::ofstream f(t + ".tmp"); f << cur_term_ << ' ' << (voted_for_.empty() ? "-" : voted_for_) << "\n"; } os::rename(t + ".tmp", t); }
  void init_election() {
    { std::ifstream f(o_.dir + "/election.txt"); std::string v; if (f >> cur_term_ >> v) voted_for_ = v == "-" ? "" : v; }
    { std::ifstream f(o_.dir + "/swarm.id"); f >> swarm_id_; }
    { std::ifstream f(state_dir() + "/master.txt"); std::string line; while (std::getline(f, line)) { std::istringstream ls(line); std::string k; if (!(ls >> k)) continue; if (k == "seq") ls >> seq_; } }
    { std::ifstream f(state_dir() + "/master.txt"); std::stringstream ss; ss << f.rdbuf(); read_keys(ss.str()); }
    leader_host_ = o_.master_host; leader_port_ = o_.master_port; last_ok_ = now_s();
  }
  // ---- software updates (src/update.hpp, docs/DESIGN.md "Updates") -------------------------------------------------------------------------------------------------------------------------------
  update::Manifest upd_; std::string upd_root_, loc_token_ = "-", adv_upd_ = "-", upd_bad_; std::atomic<bool> prob_active_{false}, upd_rejected_{false}, upd_staged_{false}, upd_go_{false}, upd_busy_{false}, upd_applying_{false}; double upd_try_ = 0, upd_bad_t_ = 0, prob_t0_ = 0, hb_since_ = 0, prob_limit_ = 180; update::Probation prob_;   // prob_: set while the program that an update has just installed has to show that it works
  // What a node that runs for weeks must not let grow: its trainer's log is rotated (copy and truncate: the trainer holds it open), and of the staged update packages only the newest two are kept.
  void housekeeping() {
    logrotate::rotate_if_big(o_.dir + "/trainer.log"); logrotate::prune_old(o_.dir + "/update", "", ".tar.gz", 2);
  }
  unsigned long hk_tick = 0;
  std::string prob_file() const { return o_.dir + "/update/probation"; }
  std::string bad_file() const { return o_.dir + "/update/bad"; }
  std::string stage_file(const update::Manifest& m) const { return o_.dir + "/update/" + m.sha512.substr(0, 32) + ".tar.gz"; }
  static std::string parse_location(const std::string& s) {   // "LAT,LON[,NAME]" -> "lat,lon,name" (one word; coordinates rounded to 0.1 degree), "-" for none
    if (s.empty()) return "-";
    const std::string canon = places::parse(s); double la = 0, lo = 0; char nm[200] = ""; const int got = canon.empty() ? 0 : sscanf(canon.c_str(), "%lf,%lf,%199[^\n]", &la, &lo, nm);
    if (got < 2) { fprintf(stderr, "--location: expected a large city (for example Berlin) or LAT,LON[,NAME] in degrees (for example 52.5,13.4,Berlin), got '%s'\n", s.c_str()); exit(2); }
    std::string name; for (const char* c = nm; *c; c++) { if (*c == ' ') name += '_'; else if ((unsigned char)*c >= 0x80 || isalnum((unsigned char)*c) || *c == '_' || *c == '-' || *c == '.') name += *c; }
    char b[64]; snprintf(b, sizeof b, "%.1f,%.1f,", std::round(la * 10) / 10, std::round(lo * 10) / 10); return std::string(b) + (name.empty() ? "-" : name.substr(0, 60));
  }
  std::mutex loc_mu_;
  std::string loc_get() { std::lock_guard<std::mutex> lk(loc_mu_); return loc_token_; }
  void loc_auto() {   // no --location: ask the geo-IP service where this node's own internet connection is (the service sees the router's public address; nothing about the node is sent)
    if (loc_token_ != "-" || !geoip::enabled()) return;
    std::thread([this] { for (;;) { geoip::Place p; try { p = geoip::parse(net::http_call(geoip::host(), "GET", "/json/?fields=status,lat,lon,city,countryCode")); } catch (std::exception&) {}
      int wait = 300; if (p.known) { char b[160]; snprintf(b, sizeof b, "%.1f,%.1f,%s", p.lat, p.lon, p.name.empty() ? "-" : p.name.c_str()); std::lock_guard<std::mutex> lk(loc_mu_); loc_token_ = b; wait = 3600; }
      for (int i = 0; i < wait; i++) std::this_thread::sleep_for(std::chrono::seconds(1)); } }).detach(); }
  void note_once(const std::string& msg) { static std::mutex m; static std::map<std::string, double> seen; std::lock_guard<std::mutex> lk(m); const double t = now_s(); auto it = seen.find(msg); if (it != seen.end() && t - it->second < 600) return; seen[msg] = t; fprintf(stderr, "[worker %s] %s\n", net::disp(o_.name).c_str(), msg.c_str()); fflush(stderr); }
  void init_update() {
    loc_token_ = parse_location(o_.location); loc_auto(); upd_root_ = update::install_root(); const char* e = getenv("SYNCZERO_AUTOUPDATE");
    if (!o_.autoupdate || (e && std::string(e) == "off")) { upd_root_.clear(); printf("[worker %s] automatic updates are switched off\n", net::disp(o_.name).c_str()); return; }
    if (upd_root_.empty()) { printf("[worker %s] this program is not a release install (no START-HERE.txt next to it): it does not update itself\n", net::disp(o_.name).c_str()); return; }
    std::error_code ec; fs::create_directories(o_.dir + "/update", ec); update::cleanup_old(upd_root_);
    printf("[worker %s] automatic updates: this is release %s in %s; a newer one that the owner puts into the swarm is installed by itself\n", net::disp(o_.name).c_str(), update::running_version().c_str(), upd_root_.c_str());
    if (const char* pl = getenv("SYNCZERO_UPDATE_PROBATION_S")) prob_limit_ = std::max(5.0, atof(pl));
    prob_ = update::probation_load(prob_file());
    if (!prob_.empty()) {
      if (prob_.version != update::running_version()) { fs::remove(prob_file(), ec); prob_ = update::Probation(); }   // (another program runs: the update was replaced or undone)
      else {
        prob_.starts++; update::probation_save(prob_file(), prob_); prob_t0_ = now_s(); prob_active_ = true;   // (told to the leader with the heartbeat: the next node waits until this one is confirmed)
        printf("[worker %s] release %s was installed by an update (start %d): it has to hear the leader steadily (30 s, or half the limit) within %.0f s, otherwise the previous program is put back\n", net::disp(o_.name).c_str(), prob_.version.c_str(), prob_.starts, prob_limit_);
        if (prob_.starts >= 3) rollback_now("it has started " + std::to_string(prob_.starts) + " times without ever being healthy", false);
      }
    }
  }
  void probation_tick() {   // after an update: healthy for 30 s -> keep it; not healthy in time -> back to the previous program
    if (prob_.empty()) return; const double t = now_s(); double ok; { std::lock_guard<std::mutex> lk(lmu_); ok = last_ok_; }
    if (t - ok < 5) { if (hb_since_ == 0) hb_since_ = t; } else hb_since_ = 0;
    if (hb_since_ > 0 && t - hb_since_ >= std::min(30.0, prob_limit_ / 2) && !getenv("SYNCZERO_TEST_NEVER_HEALTHY")) {
      std::error_code ec; prob_active_ = false; fs::remove(prob_file(), ec); fprintf(stderr, "[worker %s] release %s works here (the leader has been heard steadily): kept\n", net::disp(o_.name).c_str(), prob_.version.c_str()); fflush(stderr); prob_ = update::Probation(); return; }
    if (t - prob_t0_ > prob_limit_) rollback_now("it was not healthy within " + std::to_string((int)prob_limit_) + " s", true);
  }
  void rollback_now(const std::string& why, bool running) {   // put the previous program back, remember that this release is bad here, start again
    if (upd_applying_.exchange(true)) return; const update::Probation p = prob_; std::error_code ec;
    fprintf(stderr, "[worker %s] release %s does not work here (%s): putting the previous program back\n", net::disp(o_.name).c_str(), p.version.c_str(), why.c_str()); fflush(stderr);
    std::string err; if (!update::rollback(upd_root_, p.sha, p.moves, err)) { fs::remove(prob_file(), ec); prob_ = update::Probation(); upd_applying_ = false; note_once("cannot put the previous program back: " + err + " (the node keeps running release " + p.version + ")"); return; }
    { const int undone = formats::undo_migrations(o_.dir, p.version); if (undone) fprintf(stderr, "[worker %s] the changes release %s made to this node's data were undone (%d migration%s): the previous program can read it again\n", net::disp(o_.name).c_str(), p.version.c_str(), undone, undone == 1 ? "" : "s"); }
    prob_active_ = false; update::bad_add(bad_file(), p.sha); fs::remove(prob_file(), ec); prob_ = update::Probation();
    stop_and_restart("the previous program is back in " + upd_root_ + "; starting it", running);
  }
  void stop_and_restart(const std::string& msg, bool running) {   // end what this node runs (the trainer with its final snapshot, the leader role if it is here), then start again from the program in the install folder
    if (running) {
      stop_trainer_for_shutdown(180);
      pid_t mc; { std::lock_guard<std::mutex> lk(lmu_); mc = child_; }
      if (mc > 0) { os::stop(mc); for (int i = 0; i < 50; i++) { if (os::reap(mc)) break; usleep(100000); if (i == 49) { os::kill_hard(mc); for (int w = 0; w < 50 && !os::reap(mc); w++) usleep(100000); } } }
    }
    fprintf(stderr, "[worker %s] %s\n", net::disp(o_.name).c_str(), msg.c_str()); fflush(stderr); fflush(stdout);
    update::restart(upd_root_);
  }
  std::string pinned_owner(const std::string& seen) {   // the owner key this node trusts for updates: the first one it ever saw (a leader that presents another one cannot push code to it)
    const std::string f = o_.dir + "/owner.pin"; std::string p; { std::ifstream in(f); in >> p; }
    if (p.empty() && seen.size() == 64) { std::ofstream(f) << seen << "\n"; p = seen; }
    if (!p.empty() && !seen.empty() && p != seen) note_once("the owner key this swarm announces is not the one this node pinned (" + p.substr(0, 16) + "...): updates are ignored. If the swarm really has a new owner, delete " + f);
    return p;
  }
  void update_tick() {   // every second, after the heartbeat: is there a newer release, is it here, is it my turn?
    if (upd_root_.empty() || upd_applying_) return;
    probation_tick(); if (upd_applying_) return;
    update::Manifest m; std::string owner, http; { std::lock_guard<std::mutex> lk(lmu_); m = upd_; owner = owner_pk_; http = leader_http_; }
    if (m.empty()) { upd_rejected_ = false; return; }
    upd_rejected_ = update::bad_has(bad_file(), m.sha512);   // (told to the leader with the heartbeat: a release that failed here is not rolled out further)
    if (!update::version_newer(m.version, update::running_version())) return;
    if (upd_rejected_) { note_once("release " + m.version + " was rolled back on this node earlier: not tried again"); return; }
    if (m.platform != update::platform_name()) { note_once("release " + m.version + " is for " + m.platform + ", this node is " + update::platform_name() + ": not installed"); return; }
    if (m.numerics != numerics_class()) { note_once("release " + m.version + " computes with another arithmetic (" + m.numerics + ", this node: " + numerics_class() + "): it is not installed by itself - the owner decides that"); return; }
    const double t = now_s(); if (m.sha512 == upd_bad_ && t - upd_bad_t_ < 600) return;
    const std::string pin = pinned_owner(owner); if (pin.empty() || !m.verify(pin)) { note_once("release " + m.version + " is not signed by the owner key this node pinned: ignored"); return; }
    if (!upd_staged_) { if (t - upd_try_ > 5 && !upd_busy_.exchange(true)) { upd_try_ = t; std::thread([this, m, http] { stage_update(m, http); upd_busy_ = false; }).detach(); } return; }
    if (upd_go_) apply_update(m);
  }
  void stage_update(const update::Manifest& m, const std::string& http) {   // fetch the package from the leader, check it against the signed manifest, keep it (also where a leader role here would serve it from)
    try {
      const std::string pkg = net::http_call(http, "GET", "/update"); if (!m.matches(pkg)) { note_once("the package the leader sent is not the one release " + m.version + " names: not used"); return; }
      std::error_code ec; fs::create_directories(o_.dir + "/update", ec); fs::create_directories(state_dir(), ec);
      { std::ofstream f(stage_file(m) + ".tmp", std::ios::binary); f << pkg; } os::rename(stage_file(m) + ".tmp", stage_file(m));
      { std::ofstream f(state_dir() + "/update.pkg.tmp", std::ios::binary); f << pkg; } os::rename(state_dir() + "/update.pkg.tmp", state_dir() + "/update.pkg");
      { std::lock_guard<std::mutex> lk(lmu_); if (upd_.sha512 == m.sha512) upd_staged_ = true; }
      fprintf(stderr, "[worker %s] release %s (%.1f MB) is here and checked; it is installed when the leader says it is this node's turn\n", net::disp(o_.name).c_str(), m.version.c_str(), pkg.size() / 1e6);
    } catch (std::exception&) {}
  }
  void apply_update(const update::Manifest& m) {   // install, stop what this node runs (the trainer ends with its final snapshot, the leader role if it is here), start again from the new program
    if (upd_applying_.exchange(true)) return;
    fprintf(stderr, "[worker %s] updating from %s to %s ...\n", net::disp(o_.name).c_str(), update::running_version().c_str(), m.version.c_str()); fflush(stderr);
    std::string err; update::Moves moves; if (!update::install(stage_file(m), m, upd_root_, err, &moves, data_needs())) { upd_bad_ = m.sha512; upd_bad_t_ = now_s(); upd_applying_ = false; note_once("the update to " + m.version + " failed (the installed program is untouched): " + err); return; }
    { update::Probation p; p.version = m.version; p.sha = m.sha512; p.starts = 0; p.moves = moves; update::probation_save(prob_file(), p); }   // (the new program must show that it works: see probation_tick)
    stop_and_restart("release " + m.version + " installed in " + upd_root_ + "; starting it", true);
  }

  void on_leader_reply(const net::Reply& r) {   // "OK <term> <state version> <control host:port> <http host:port> <swarm>" + roster + maybe state
    std::istringstream is(r.line); std::string ok, ctl, http, sw, tkh, uph, go, wd; unsigned long term = 0, seq = 0; is >> ok >> term >> seq >> ctl >> http >> sw >> tkh >> uph >> go >> wd; if (wd == "1") send_full_ = true;   // (wd: the leader's list of this node's chunks does not match: send the whole list)
    std::lock_guard<std::mutex> lk(lmu_);
    if (term < leader_term_) return;   // an old leader that still answers
    adv_tok_ = tkh.empty() ? "-" : tkh; upd_go_ = go == "1";   // (go: the leader says it is this node's turn to install the release it holds)
    leader_term_ = term; if (term > cur_term_) { cur_term_ = term; voted_for_.clear(); persist_election(); }
    last_ok_ = now_s();
    const size_t cp = ctl.rfind(':'); if (cp != std::string::npos) { leader_host_ = ctl.substr(0, cp); leader_port_ = atoi(ctl.c_str() + cp + 1); }
    leader_http_ = http;
    if (!sw.empty() && swarm_id_.empty()) { swarm_id_ = sw; std::ofstream(o_.dir + "/swarm.id") << sw << "\n"; }   // the first swarm this directory joins is the one it belongs to
    else if (!sw.empty() && swarm_id_ != sw) {   // there is ONE swarm: a directory full of its shards must not become part of another one (the other leader would overwrite them)
      fprintf(stderr, "[worker %s] the leader at %s leads a different swarm (%.8s) than the one this node belongs to (%.8s). There is only one swarm: stop the other one, or give this node a new --dir.\n", net::disp(o_.name).c_str(), ctl.c_str(), sw.c_str(), swarm_id_.c_str()); fflush(stderr); _exit(2); }
    std::istringstream ps(r.payload); std::string tag; size_t n = 0; if (!(ps >> tag >> n) || tag != "R") return;
    roster_.clear(); for (size_t i = 0; i < n; i++) { Peer pe; int e = 1, a = 1; if (ps >> pe.id >> pe.host >> pe.port >> e >> a) { pe.elig = e != 0; pe.alive = a != 0; roster_.push_back(pe); } }
    const size_t at = r.payload.find("\nS\n");
    if (at != std::string::npos && seq > seq_) {   // I am behind: keep the master's durable state, atomically
      fs::create_directories(state_dir()); const std::string f = state_dir() + "/master.txt";
      { std::ofstream o(f + ".tmp"); o << r.payload.substr(at + 3); } os::rename(f + ".tmp", f); seq_ = seq;
      read_keys(r.payload.substr(at + 3));   // who the owner is (empty: an open swarm) and which nodes may train
    }
  }
  void rediscover() {   // the leader is silent: maybe a new one announced itself on the network
    for (auto& i : beacon::discover(0.6, false)) {
      std::lock_guard<std::mutex> lk(lmu_);
      if (!swarm_id_.empty() && i.swarm_id != swarm_id_) continue;
      if (i.term >= leader_term_ && (i.ctl_host != leader_host_ || i.ctl_port != leader_port_)) { leader_host_ = i.ctl_host; leader_port_ = i.ctl_port; leader_http_ = i.http_host + ":" + std::to_string(i.http_port); }
    }
  }
  // Two masters of one swarm and the same term - all the nodes were started at once, and each, finding nobody leading, took the lead - are two leaders with two states. The masters announce
  // themselves on the network every two seconds, so each hears the other: the one with the smaller control port stays (the rule of the LEADER message), a lower term always yields.
  double last_rival_ = 0;
  void check_rival() {
    { std::lock_guard<std::mutex> lk(lmu_); if (child_ <= 0 || now_s() - last_rival_ < 3.0) return; last_rival_ = now_s(); }
    static const bool dbg = getenv("SYNCZERO_DEBUG_RIVAL") != nullptr; const auto heard = beacon::discover_all(0.9);
    if (dbg) { std::lock_guard<std::mutex> lk(lmu_); fprintf(stderr, "[worker %s] rival check: my master term %lu control %d; announcements heard: %zu", net::disp(o_.name).c_str(), child_term_, leader_port_, heard.size()); for (auto& i : heard) fprintf(stderr, " [swarm %.6s term %lu control %d]", i.swarm_id.c_str(), i.term, i.ctl_port); fprintf(stderr, " (my swarm %.6s)\n", swarm_id_.c_str()); }
    for (auto& i : heard) {
      std::lock_guard<std::mutex> lk(lmu_);
      if (child_ <= 0 || (!swarm_id_.empty() && i.swarm_id != swarm_id_)) continue;
      if (i.ctl_port == leader_port_) continue;   // my own announcement (the control port of my master)
      if (!(i.term > child_term_ || (i.term == child_term_ && i.ctl_port < leader_port_))) continue;
      fprintf(stderr, "[worker %s] another master (%s:%d, term %lu) leads this swarm and wins: I end my master role and follow it\n", net::disp(o_.name).c_str(), i.ctl_host.c_str(), i.ctl_port, i.term);
      os::kill_hard(child_); leader_term_ = i.term; if (i.term > cur_term_) { cur_term_ = i.term; voted_for_.clear(); persist_election(); }
      leader_host_ = i.ctl_host; leader_port_ = i.ctl_port; leader_http_ = i.http_host + ":" + std::to_string(i.http_port); last_ok_ = now_s(); elect_wait_ = 0; break;
    }
  }
  void maybe_elect() {
    if (!o_.eligible) return;
    double wait;
    { std::lock_guard<std::mutex> lk(lmu_);
      if (child_ > 0 || last_ok_ <= 0) return;
      if (state_format_seen_ > formats::kState()) { static double nt = 0; if (now_s() - nt > 600) { nt = now_s(); fprintf(stderr, "[worker %s] the swarm's state is in format %d, newer than this program reads (%d): this node cannot take over as leader until it is updated\n", net::disp(o_.name).c_str(), state_format_seen_, formats::kState()); } return; }
      if (adv_tok_ != "-" && adv_tok_ != tok_hash_) return;   // the swarm has a tokenizer and I do not have it yet: I could not lead it
      const double silent = now_s() - last_ok_; if (silent < 3.0) return;
      if (silent >= 3.0 && now_s() - last_look_ > 3.0) { last_look_ = now_s(); lmu_.unlock(); rediscover(); lmu_.lock(); if (now_s() - last_ok_ < 3.0) return; }
      if (seq_ == 0) return;   // nothing to lead with: I never received the master's state
      static thread_local std::mt19937 rng{std::random_device{}()};
      if (elect_wait_ == 0) elect_wait_ = 5.0 + std::uniform_real_distribution<double>(0.0, 4.0)(rng);   // randomised, so nodes do not all stand at once
      wait = elect_wait_;
      if (silent < wait) return; }
    run_election();
  }
  void run_election() {
    unsigned long term, myseq; std::vector<Peer> peers;
    { std::lock_guard<std::mutex> lk(lmu_); term = ++cur_term_; voted_for_ = o_.name; persist_election(); peers = roster_; myseq = seq_; elect_wait_ = 0; }
    int voters = 1, votes = 1;
    for (auto& p : peers) {
      if (p.id == o_.name || !p.elig || !p.alive) continue;
      voters++;
      auto r = net::rpc(p.host, p.port, "VOTE " + std::to_string(term) + " " + o_.name + " " + std::to_string(myseq), nullptr, 500, 1500);
      if (r.ok && r.line.rfind("OK granted", 0) == 0) votes++;
    }
    fprintf(stderr, "[worker %s] the master is silent: election for term %lu got %d of %d votes\n", net::disp(o_.name).c_str(), term, votes, voters);
    if (votes * 2 > voters) become_leader(term, peers);
    else { std::lock_guard<std::mutex> lk(lmu_); last_ok_ = now_s(); }   // try again after another timeout
  }
  void become_leader(unsigned long term, const std::vector<Peer>& peers) {
    const std::string exe = os::exe_path();
    if (exe.empty()) { fprintf(stderr, "[worker] cannot find my own executable to start the master role\n"); return; }
    std::string old_host; int old_port; { std::lock_guard<std::mutex> lk(lmu_); old_host = leader_host_; old_port = leader_port_; }
    const std::string af = o_.dir + "/leader.announce", sd = state_dir(), t = std::to_string(term), lh = o_.host.rfind("127.", 0) == 0 ? "127.0.0.1" : "0.0.0.0";
    std::error_code ec; fs::remove(af, ec);
    std::string http_hint = "0"; { std::ifstream f(sd + "/master.txt"); std::string line; while (std::getline(f, line)) { std::istringstream ls(line); std::string k; int v; if (ls >> k >> v && k == "http_port") http_hint = std::to_string(v); } }
    if (http_hint == "0" && !o_.http_hint.empty()) http_hint = o_.http_hint;   // a swarm created here has no API port yet: the conventional one
    std::vector<std::string> margs = {"synczero", "master", "--dir", sd, "--host", lh, "--port", std::to_string(o_.ctl_port), "--http", http_hint, "--term", t, "--child", "--node-id", o_.name, "--announce", af};
    if (!o_.advertise.empty()) { margs.push_back("--advertise"); margs.push_back(o_.advertise); }   // (the leader tells the swarm the address the owner gave, not the one it finds on its network card)
    const pid_t pid = (pid_t)os::spawn(exe, margs);
    if (pid < 0) { perror("spawn"); return; }
    int ctl = 0, http = 0;
    for (int i = 0; i < 100; i++) { std::ifstream f(af); if (f >> ctl >> http) break; ctl = 0; if (os::reap(pid)) { fprintf(stderr, "[worker] the master role could not start\n"); return; } usleep(100000); }
    if (!ctl) { os::kill_hard(pid); for (int w = 0; w < 50 && !os::reap(pid); w++) usleep(100000); fprintf(stderr, "[worker] the master role did not come up in time\n"); return; }
    { std::lock_guard<std::mutex> lk(lmu_); child_ = pid; child_term_ = term; leader_term_ = term; leader_host_ = o_.host; leader_port_ = ctl; leader_http_ = o_.host + ":" + std::to_string(http); last_ok_ = now_s(); }
    std::thread([this, pid] { while (!os::reap(pid)) std::this_thread::sleep_for(std::chrono::milliseconds(200)); std::lock_guard<std::mutex> lk(lmu_); if (child_ == pid) { child_ = -1; fprintf(stderr, "[worker %s] my master role has ended\n", net::disp(o_.name).c_str()); } }).detach();
    if (!old_host.empty() && old_port > 0) net::rpc(old_host, old_port, "DEPOSE " + t, nullptr, 300, 500);   // the previous leader (even a frozen one: it reads this when it wakes up)
    const std::string msg = "LEADER " + t + " " + o_.name + " " + o_.host + " " + std::to_string(ctl) + " " + o_.host + " " + std::to_string(http) + " " + swarm_id_;
    for (auto& p : peers) if (p.id != o_.name) net::rpc(p.host, p.port, msg, nullptr, 300, 1000);
    fprintf(stderr, "[worker %s] ELECTED master for term %lu: control %s:%d, API http://%s:%d\n", net::disp(o_.name).c_str(), term, o_.host.c_str(), ctl, o_.host.c_str(), http);
  }

  int lock_fd_ = -1; std::atomic<int> api_bound_{0}; std::unique_ptr<Gateway> gw_;
  crypto::KeyPair node_key_; std::atomic<double> bench_{1.0};   // this node's own key pair (its identity towards the leader) and the speed of one thread of this machine (GFLOP/s)
  void node_identity() {   // a key pair of its own, made once and kept next to the ID
    const std::string p = o_.dir + "/node.key";
    if (!auth::load_key(p, node_key_)) { node_key_ = crypto::KeyPair::generate(); auth::save_key(p, node_key_); }
    net::set_identity(node_key_);   // this node's connections to other machines are made with its own key: whoever is at the other end knows WHICH node this is
    if (const char* e = getenv("SYNCZERO_BENCH_GFLOPS")) bench_ = std::max(0.01, atof(e));   // (a test or an operator can fix it)
  }
  // How fast is one thread of this machine? Measured in the background once the node is up and listening (a node must not make the swarm wait for it: a node that has just
  // been restarted has to answer at once): the best of three short runs, reported with the heartbeats (until then the leader assumes an average machine).
  void measure_speed() {
    if (getenv("SYNCZERO_BENCH_GFLOPS")) return;
    std::thread([this] {
      const int n = 192; std::vector<float> a((size_t)n * n, 0.5f), b((size_t)n * n, 0.25f), c((size_t)n * n); ThreadPool tp(1); double best = 0;
      for (int round = 0; round < 3; round++) {
        const auto t0 = std::chrono::steady_clock::now(); long reps = 0; double el = 0;
        do { sgemm_with(tp, a.data(), b.data(), c.data(), n, n, n); reps++; el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); } while (el < 0.03);
        best = std::max(best, 2.0 * n * n * n * reps / el / 1e9); bench_ = std::max(0.1, best);
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
      }
    }).detach();
  }
  // ---- the swarm trains by itself (docs/DESIGN.md, "A living model that hibernates") -----------------------------------------------------------------------------
  // A node that holds the owner's key (<dir>/owner.key) can train the swarm. When the swarm's state says that it should train by itself (`synczero ctl train on`), such a node keeps ONE
  // trainer running as a child process (`synczero dtrain --steps 0 ...`): it starts it when the model is whole and nobody else trains, starts it again when it ends or when the options
  // change, and stops it - cleanly, with a final snapshot - when the intent is turned off or when this node is told to stop (SIGTERM / SIGINT). So when the first nodes come back after
  // the whole swarm was off, training goes on from the last snapshot by itself; nobody starts anything. (The trainer needs the owner's key and nothing else is special about the node.)
  std::atomic<int> trainer_state_{0};   // sent with every heartbeat: 0 no owner key here, 1 this node can run the trainer, 2 it does
  std::mutex trmu_; pid_t trainer_pid_ = -1; bool shutting_down_ = false;
  std::string trainer_id() const { return "auto-" + o_.name.substr(0, 8); }
  bool read_intent(std::string& args) {   // the replicated state says: does the swarm train by itself (it does, unless the owner turned it off), and with which options
    args.clear(); std::ifstream f(state_dir() + "/master.txt"); if (!f) return false;   // (no state yet: nothing to go by)
    std::string line;
    while (std::getline(f, line)) if (line.rfind("train_intent", 0) == 0) {
      std::istringstream ls(line.substr(12)); std::string st; ls >> st; std::string rest; std::getline(ls, rest); args = intent::normalize(rest); std::string why; if (!intent::valid(args, why)) args.clear();
      return st != "off";
    }
    return true;   // an older state without the line: the default
  }
  bool swarm_ready_for_trainer(std::string& why) {   // the model is whole (every shard has a live copy) and nobody else trains it
    std::string http; { std::lock_guard<std::mutex> lk(lmu_); http = leader_http_; }
    if (http.empty()) { why = "no leader known"; return false; }
    try {
      const Json st = Json::parse(net::http_call(http, "GET", "/status"));
      if (st.get("health").s == "red") { why = "the model is not complete yet (some shard has no live copy)"; return false; }
      if (st.get("data").get("shards").num() == 0) { why = "the swarm holds no corpus yet (synczero data add FILE)"; return false; }
      return true;   // (whether somebody else trains is the leader's to say: it refuses a second trainer while the first one keeps reporting, and this node tries again later)
    } catch (std::exception& e) { why = e.what(); return false; }
  }
  pid_t spawn_trainer(const std::string& args) {
    const std::string exe = os::exe_path(); if (exe.empty()) return -1;
    std::string http; { std::lock_guard<std::mutex> lk(lmu_); http = leader_http_; }
    std::vector<std::string> v = {"synczero", "dtrain"}; bool no_grow = false, has_grow = false;
    for (auto& t : intent::split(args)) { if (t == "--no-grow") no_grow = true; else { if (t == "--grow") has_grow = true; v.push_back(t); } }   // (the first occurrence of an option wins: the owner's own come first)
    if (!no_grow && !has_grow) v.push_back("--grow");   // THE SWARM GROWS BY DEFAULT: a block is added when the disks have room and more training at this size no longer helps (`ctl train on --no-grow` for a model of one size)
    const bool owner = fs::exists(o_.dir + "/owner.key");   // the owner's key if it is here, else this node's own key as an allowed trainer
    for (const char* t : {"--steps", "0", "--master", "", owner ? "--owner-key" : "--trainer-key", "", "--trainer-id", "", "--supervised", "--log-every", "50"}) v.push_back(t);
    for (size_t i = 0; i < v.size(); i++) { if (v[i] == "--master") v[i + 1] = http; else if (v[i] == "--owner-key") v[i + 1] = o_.dir + "/owner.key"; else if (v[i] == "--trainer-key") v[i + 1] = o_.dir + "/node.key"; else if (v[i] == "--trainer-id") v[i + 1] = trainer_id(); }
    const std::string logf = o_.dir + "/trainer.log";
    return (pid_t)os::spawn(exe, v, {logf, true});   // (the trainer does not inherit the node's sockets and directory lock: they must end with the node, not with a trainer that outlives it)
  }
  // May this node run the swarm's trainer? Yes if the owner's key is here, or if the owner has allowed THIS node to train (`ctl trainer allow NODE`: its own node key then signs the run, for training only).
  int may_train() {   // 0 no, 1 with the owner's key, 2 as an allowed trainer
    if (fs::exists(o_.dir + "/owner.key")) return 1;
    std::lock_guard<std::mutex> lk(lmu_); return trainers_.count(crypto::hex(node_key_.pk, 32)) ? 2 : 0;
  }
  // ---- browser helpers (docs/BROWSER-HELPER.md): on the node that holds the owner key a child process, `synczero islands serve --at-holders --lazy --web-port P`, keeps the helper page open. While a browser is
  // helping, that process runs the trainer in outer mode, and this node's normal trainer steps aside (the swarm accepts one trainer); when the helpers are gone it ends, and the normal trainer starts again.
  std::atomic<pid_t> door_pid_{-1}; std::atomic<double> door_asked_{0}; std::atomic<bool> door_hold_{false};
  bool helpers_hold() {   // asked at most every 2 seconds: is a browser helping (or is the outer-mode trainer still running)?
    if (o_.helper_port <= 0 || door_pid_ <= 0) return false; const double t = now_s(); if (t - door_asked_ < 2) return door_hold_;
    door_asked_ = t; bool h = false; try { const Json j = Json::parse(net::http_call("127.0.0.1:" + std::to_string(o_.helper_port), "GET", "/h/stats")); h = j.get("active").num() > 0 || j.get("trainer").b; } catch (std::exception&) {}
    if (h != door_hold_.load()) { door_hold_ = h; fprintf(stderr, "[worker %s] %s\n", net::disp(o_.name).c_str(), h ? "a browser helper is here: the swarm's own training steps aside for it" : "no browser helper any more: the swarm's own training goes on"); fflush(stderr); }
    return h;
  }
  bool swarm_ready_for_door(std::string& why) { std::string http; { std::lock_guard<std::mutex> lk(lmu_); http = leader_http_; } if (http.empty()) { why = "no leader"; return false; } try { const Json st = Json::parse(net::http_call(http, "GET", "/status")); const std::string h = st.get("health").s; if (h != "green" && h != "yellow") return false;
      for (auto& sh : st.get("shards").a) { bool fresh = false; for (auto& c : sh.get("copies").a) if (c.get("fresh").b) fresh = true; if (!fresh) { why = "shard " + sh.get("name").s + " has no fresh copy yet"; return false; } } return true; } catch (std::exception& e) { why = e.what(); return false; } }   // (green: every shard has its copies; yellow: every shard is there, a copy is missing; anything else - red, or no verdict yet at the very start - is not ready)
  // ---- the int8 quality gate (docs/DAYNIGHT.md): on the node that holds the owner key, every int8_gate_every_h hours (and shortly after the swarm first has a model and a corpus) a child process, `synczero int8 gate --enable`,
  // measures the int8 copy against the float32 model and tells the leader whether it may be served. A failure (no corpus yet, shards between versions) is tried again in 15 minutes.
  void supervise_int8_gate() {
    if (o_.int8_gate_every_h <= 0 || getenv("SYNCZERO_NO_HELPERS")) return;
    std::thread([this] {
      const std::string okey = o_.dir + "/owner.key", stamp = o_.dir + "/int8gate.last", logf = o_.dir + "/int8gate.log"; double retry_at = 0;
      for (;;) {
        for (int i = 0; i < 20; i++) { { std::lock_guard<std::mutex> lk(trmu_); if (shutting_down_) return; } std::this_thread::sleep_for(std::chrono::milliseconds(500)); }
        const double wall = (double)std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count(); double last = 0; { std::ifstream f(stamp); f >> last; }
        if (!fs::exists(okey) || wall - last < o_.int8_gate_every_h * 3600 || wall < retry_at) continue;
        std::string http; { std::lock_guard<std::mutex> lk(lmu_); http = leader_http_; } std::string why; if (http.empty() || !swarm_ready_for_trainer(why)) continue;   // (a model that is whole, and a corpus to measure on)
        const std::string exe = os::exe_path(); if (exe.empty()) continue;
        const long pid = os::spawn(exe, {"synczero", "int8", "gate", "--master", http, "--owner-key", okey, "--dir", o_.dir + "/int8gate", "--enable"}, {logf, true}); if (pid <= 0) { retry_at = wall + 900; continue; }
        int rc = -1; while (!os::reap(pid, &rc)) std::this_thread::sleep_for(std::chrono::milliseconds(500));
        if (rc == 0) { { std::ofstream f(stamp + ".tmp"); f << (long)wall << "\n"; } os::rename(stamp + ".tmp", stamp); fprintf(stderr, "[worker %s] the int8 quality gate ran (%s/int8gate.log); next in %.4g h\n", net::disp(o_.name).c_str(), o_.dir.c_str(), o_.int8_gate_every_h); }
        else { retry_at = wall + 900; fprintf(stderr, "[worker %s] the int8 quality gate could not run (exit %d, see %s/int8gate.log): again in 15 minutes\n", net::disp(o_.name).c_str(), rc, o_.dir.c_str()); }
        fflush(stderr);
      }
    }).detach();
  }
  void supervise_expert_profile() {
    if (o_.expert_profile_every_h <= 0 || getenv("SYNCZERO_NO_HELPERS")) return;
    std::thread([this] {
      const std::string okey = o_.dir + "/owner.key", stamp = o_.dir + "/expertprofile.last", logf = o_.dir + "/expertprofile.log"; double retry_at = 0;
      for (;;) {
        for (int i = 0; i < 20; i++) { { std::lock_guard<std::mutex> lk(trmu_); if (shutting_down_) return; } std::this_thread::sleep_for(std::chrono::milliseconds(500)); }
        const double wall = (double)std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count(); double last = 0; { std::ifstream f(stamp); f >> last; }
        if (!fs::exists(okey) || wall - last < o_.expert_profile_every_h * 3600 || wall < retry_at) continue;
        std::string http; { std::lock_guard<std::mutex> lk(lmu_); http = leader_http_; } std::string why; if (http.empty() || !swarm_ready_for_trainer(why)) continue;
        try { if (Json::parse(net::http_call(http, "GET", "/status")).get("model").get("experts").num() < 2) { retry_at = wall + 3600; continue; } } catch (std::exception&) { continue; }   // (a dense model has no experts to profile)
        const std::string exe = os::exe_path(); if (exe.empty()) continue;
        const long pid = os::spawn(exe, {"synczero", "experts", "profile", "--master", http, "--owner-key", okey, "--dir", o_.dir + "/expertprofile", "--post"}, {logf, true}); if (pid <= 0) { retry_at = wall + 900; continue; }
        int rc = -1; while (!os::reap(pid, &rc)) std::this_thread::sleep_for(std::chrono::milliseconds(500));
        if (rc == 0) { { std::ofstream f(stamp + ".tmp"); f << (long)wall << "\n"; } os::rename(stamp + ".tmp", stamp); fprintf(stderr, "[worker %s] the experts were profiled (%s/expertprofile.log); next in %.4g h\n", net::disp(o_.name).c_str(), o_.dir.c_str(), o_.expert_profile_every_h); }
        else { retry_at = wall + 900; fprintf(stderr, "[worker %s] the expert profile could not run (exit %d, see %s/expertprofile.log): again in 15 minutes\n", net::disp(o_.name).c_str(), rc, o_.dir.c_str()); }
        fflush(stderr);
      }
    }).detach();
  }
  // The PEERS list (src/seeds.hpp): every half hour this node writes down the nodes of the swarm that can be reached from outside (a public address), so that a start of this computer when no seed answers has others to try.
  void supervise_peers() {
    if (getenv("SYNCZERO_NO_PEERS")) return;
    std::thread([this] {
      for (int tick = 0;; tick++) {
        for (int i = 0; i < (tick == 0 ? 120 : 3600); i++) { { std::lock_guard<std::mutex> lk(trmu_); if (shutting_down_) return; } std::this_thread::sleep_for(std::chrono::milliseconds(500)); }
        std::string http; { std::lock_guard<std::mutex> lk(lmu_); http = leader_http_; } if (http.empty()) continue;
        try {
          const Json st = Json::parse(net::http_call(http, "GET", "/status")); std::vector<std::string> v; auto pub = [](const std::string& hp) { const size_t c = hp.rfind(':'); return c != std::string::npos && !hp.empty() && !net::private_address(hp.substr(0, c)) && hp.rfind("127.", 0) != 0; };
          const std::string api = st.get("master").get("address").s; if (pub(api)) v.push_back(api);
          for (auto& n : st.get("nodes").a) if (n.get("state").s == "alive") { const std::string a = n.get("address").s; if (pub(a) && std::find(v.begin(), v.end(), a) == v.end()) v.push_back(a); }
          if (!v.empty()) seeds::save_peers(v);
        } catch (std::exception&) {}
      }
    }).detach();
  }
  // THE CORPUS FEED (docs/ZERO-CONFIG.md): on the seed, scripts/corpus_feed.py runs in the background for as long as the node does - Wikipedia, FineWeb-Edu and Cosmopedia piece by piece, in the proportions of seedup.hpp, into the swarm
  // (`synczero data add`, with the owner's key), waiting when there is no room and going on where it stopped (<dir>/feed.json). It is started again, with a growing pause, if it ends.
  void supervise_corpus_feed() {
    if (!o_.feed || getenv("SYNCZERO_NO_FEED")) return;
    std::thread([this] {
      auto parse_size_bytes = [](const std::string& t) -> size_t { if (t.empty()) return 0; char* e = nullptr; const double v = strtod(t.c_str(), &e); size_t m = 1; if (e && *e) { switch (toupper(*e)) { case 'K': m = 1ull << 10; break; case 'M': m = 1ull << 20; break; case 'G': m = 1ull << 30; break; case 'T': m = 1ull << 40; break; default: break; } } return (size_t)(v * (double)m); };
      const std::string okey = o_.dir + "/owner.key", logf = o_.dir + "/feed.log"; double next_try = 0, backoff = 30;
      os::set_env("SYNCZERO_OWNER_KEY", okey.c_str());   // (the feeder runs `synczero data add`, which signs with the owner's key)
      for (;;) {
        for (int i = 0; i < 10; i++) { { std::lock_guard<std::mutex> lk(trmu_); if (shutting_down_) return; } std::this_thread::sleep_for(std::chrono::milliseconds(500)); }
        if (!fs::exists(okey) || now_s() < next_try) continue; std::string why; if (!swarm_ready_for_door(why)) continue;
        std::string http; { std::lock_guard<std::mutex> lk(lmu_); http = leader_http_; } if (http.empty()) continue;
        const std::string script = seedup::find_script("corpus_feed.py"), exe = os::exe_path(); std::string py = o_.feed_python; if (py.empty()) { std::ifstream f(seeds::dir() + "/python"); std::getline(f, py); }
        if (script.empty() || py.empty() || exe.empty()) { fprintf(stderr, "[worker %s] the corpus feed cannot start: %s\n", net::disp(o_.name).c_str(), script.empty() ? "scripts/corpus_feed.py is not next to the program" : "no python with pyarrow (synczero seed sets it up)"); fflush(stderr); next_try = now_s() + 3600; continue; }
        const std::string cap = o_.feed_cap.empty() ? "auto" : o_.feed_cap;   // (auto: the limit the leader sets: `synczero ctl corpus limit`)
        std::vector<std::string> fargs = {py, script, "--sources", seedup::feed_sources(), "--ratio", seedup::feed_ratio(), "--piece", o_.feed_piece, "--state", o_.dir + "/feed.json", "--work", o_.dir + "/feedwork", "--synczero", exe, "--master", http, "--chunk", "4M"}; if (cap != "off") { fargs.push_back("--max-swarm-corpus"); fargs.push_back(cap); }
        const long pid = os::spawn(py, fargs, {logf, true});
        if (pid <= 0) { next_try = now_s() + 600; continue; } fprintf(stderr, "[worker %s] feeding the corpus: Wikipedia, FineWeb-Edu and Cosmopedia, piece by piece (log: %s)\n", net::disp(o_.name).c_str(), logf.c_str()); fflush(stderr);
        const double t0 = now_s(); int rc = -1; for (;;) { if (os::reap(pid, &rc)) break; { std::lock_guard<std::mutex> lk(trmu_); if (shutting_down_) { os::stop(pid); return; } } std::this_thread::sleep_for(std::chrono::milliseconds(500)); }
        backoff = (now_s() - t0 > 600) ? 30 : std::min(1800.0, backoff * 2); next_try = now_s() + backoff; fprintf(stderr, "[worker %s] the corpus feed ended (exit %d); again in %.0f s\n", net::disp(o_.name).c_str(), rc, backoff); fflush(stderr);
      }
    }).detach();
  }
  void supervise_door() {
    if (o_.helper_port <= 0 || getenv("SYNCZERO_NO_HELPERS")) return;
    std::thread([this] {
      const std::string okey = o_.dir + "/owner.key"; double next_try = 0, backoff = 5, started = 0; bool noted = false;
      for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1000)); bool down; { std::lock_guard<std::mutex> lk(trmu_); down = shutting_down_; }
        pid_t child = door_pid_;
        if (child > 0) { int rc = -1; if (os::reap(child, &rc)) { door_pid_ = -1; door_hold_ = false; backoff = (now_s() - started > 120) ? 5 : std::min(60.0, backoff * 2); next_try = now_s() + backoff; fprintf(stderr, "[worker %s] the browser-helper door has ended (exit %d, log: %s/helperdoor.log)\n", net::disp(o_.name).c_str(), rc, o_.dir.c_str()); fflush(stderr); }
          else if (down) os::stop(child);
          continue; }
        if (down || now_s() < next_try || !fs::exists(okey)) continue;
        const std::string exe = os::exe_path(); if (exe.empty()) continue; const std::string web = fs::path(exe).parent_path().string() + "/web";
        if (!fs::exists(web + "/helper.html") || !fs::exists(web + "/helper.wasm")) { if (!noted) { noted = true; fprintf(stderr, "[worker %s] no browser-helper page next to the program (%s/helper.html): browsers cannot help here (the release packages contain it)\n", net::disp(o_.name).c_str(), web.c_str()); } continue; }
        std::string http; { std::lock_guard<std::mutex> lk(lmu_); http = leader_http_; } if (http.empty()) continue;
        { std::string why; if (!swarm_ready_for_door(why)) { next_try = now_s() + 5; continue; } }   // (the door reads the model's shape from the swarm: only when the model is whole)
        std::vector<std::string> v = {"synczero", "islands", "serve", "--at-holders", "--lazy", "--master", http, "--owner-key", okey, "--web-port", std::to_string(o_.helper_port), "--web-dir", web, "--port", "0", "--islands", "2", "--publish-every", "2", "--dir", o_.dir + "/helperdoor"}; if (const char* e = getenv("SYNCZERO_HELPER_IDLE_S")) { v.push_back("--idle-s"); v.push_back(e); }
        const pid_t pid = (pid_t)os::spawn(exe, v, {o_.dir + "/helperdoor.log", true}); if (pid <= 0) { next_try = now_s() + 30; continue; }
        door_pid_ = pid; started = now_s(); fprintf(stderr, "[worker %s] browser helpers are welcome: open http://THIS-COMPUTER:%d/helper in a browser on this network (log: %s/helperdoor.log)\n", net::disp(o_.name).c_str(), o_.helper_port, o_.dir.c_str()); fflush(stderr);
      }
    }).detach();
  }
  void supervise_trainer() {
    std::thread([this] {
      std::string running; double next_try = 0, backoff = 5, started = 0, last_note = 0; bool told = false; int was_able = 0;
      for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        const int able = may_train();
        if (able != was_able) { was_able = able; if (able) { fprintf(stderr, "[worker %s] this node %s: it keeps the swarm's trainer running whenever the model is whole and the swarm has a corpus (synczero ctl train off stops that)\n", net::disp(o_.name).c_str(), able == 1 ? "holds the owner's key" : "has been allowed by the owner to train"); fflush(stderr); } else { fprintf(stderr, "[worker %s] this node may not run the swarm's trainer (any more)\n", net::disp(o_.name).c_str()); fflush(stderr); } }
        std::string args; const bool want = able && read_intent(args), hold = want && helpers_hold(), on = want && !hold; pid_t child; bool down; { std::lock_guard<std::mutex> lk(trmu_); child = trainer_pid_; down = shutting_down_; }
        trainer_state_ = child > 0 ? 2 : (able ? 1 : 0);   // (told to the leader with every heartbeat)
        if (!able && child <= 0) continue;
        if (child > 0) {
          int rc = -1;
          if (os::reap(child, &rc)) {
            { std::lock_guard<std::mutex> lk(trmu_); trainer_pid_ = -1; } trainer_state_ = able ? 1 : 0; told = false;
            backoff = (now_s() - started > 120) ? 5 : std::min(30.0, backoff * 2); next_try = now_s() + (rc == 0 ? 2.0 : backoff);
            fprintf(stderr, "[worker %s] the swarm's trainer has ended (exit %d, log: %s/trainer.log)%s\n", net::disp(o_.name).c_str(), rc, o_.dir.c_str(), on && !down ? "; it will be started again" : ""); fflush(stderr);
          } else if ((!on || args != running) && !told) { os::stop(child); told = true; fprintf(stderr, "[worker %s] %s: the trainer is asked to stop (it ends with a final snapshot)\n", net::disp(o_.name).c_str(), !able ? "this node may not train any more" : hold ? "browser helpers took over the training" : on ? "the training options changed" : "the swarm no longer trains by itself"); fflush(stderr); }
          continue;
        }
        if (!on || down || now_s() < next_try) continue;
        std::string why;
        if (!swarm_ready_for_trainer(why)) { next_try = now_s() + 3; if (now_s() - last_note > 30) { last_note = now_s(); fprintf(stderr, "[worker %s] the swarm should train by itself; waiting: %s\n", net::disp(o_.name).c_str(), why.c_str()); fflush(stderr); } continue; }
        const pid_t pid = spawn_trainer(args);
        if (pid < 0) { next_try = now_s() + 30; continue; }
        { std::lock_guard<std::mutex> lk(trmu_); trainer_pid_ = pid; } running = args; started = now_s(); told = false; trainer_state_ = 2;
        fprintf(stderr, "[worker %s] the swarm trains by itself: started the trainer (pid %d%s%s; log: %s/trainer.log)\n", net::disp(o_.name).c_str(), (int)pid, args.empty() ? "" : ", ", args.c_str(), o_.dir.c_str()); fflush(stderr);
      }
    }).detach();
  }
  // ---- scheduled backups (README, "Backups"; `synczero backup`) -------------------------------------------------------------------------------------------------------------------
  // On the node that holds the owner key (the seed): every --backup-every hours (default 24) it runs `synczero backup DRIVE... --name synczero-backup-<date>` as a child process (the swarm's own training is paused
  // while the model is copied and goes on by itself), then `backup --verify` reads everything back against its hashes. Only a backup that verified lets the oldest ones go: the newest --backup-keep (default 3)
  // stay on every drive. A failed one is tried again after an hour. Its output goes to <node dir>/backup.log; <node dir>/backup.last holds the time of the last good one.
  std::atomic<long> backup_pid_{0};
  static std::vector<std::string> split_commas(const std::string& t) { std::vector<std::string> v; std::string cur; for (char c : t) { if (c == ',') { if (!cur.empty()) v.push_back(cur); cur.clear(); } else cur += c; } if (!cur.empty()) v.push_back(cur); return v; }
  int backup_run(const std::vector<std::string>& args, const std::string& logf) {
    const std::string exe = os::exe_path(); if (exe.empty()) return -1;
    std::vector<std::string> v = {"synczero"}; v.insert(v.end(), args.begin(), args.end());
    const long pid = os::spawn(exe, v, {logf, true}); if (pid <= 0) return -1; backup_pid_ = pid; int rc = -1;
    while (!os::reap(pid, &rc)) std::this_thread::sleep_for(std::chrono::milliseconds(500)); backup_pid_ = 0; return rc;
  }
  static int prune_backups(const std::vector<std::string>& drives, int keep) {
    int gone = 0; for (auto& d : drives) { std::error_code ec; std::vector<std::string> names;
      for (auto& e : fs::directory_iterator(d, ec)) { const std::string n = e.path().filename().string(); if (n.rfind("synczero-backup-", 0) == 0 && e.is_directory(ec)) names.push_back(n); }
      std::sort(names.begin(), names.end(), std::greater<std::string>());   // (the names are dates: newest first)
      for (size_t i = (size_t)keep; i < names.size(); i++) { fs::remove_all(d + "/" + names[i], ec); if (!ec) gone++; } }
    return gone;
  }
  void supervise_backups() {
    if (o_.backup_dir.empty()) return;
    std::thread([this] {
      const std::string okey = o_.dir + "/owner.key", stamp = o_.dir + "/backup.last", logf = o_.dir + "/backup.log", me = net::disp(o_.name);
      if (!fs::exists(okey)) { fprintf(stderr, "[worker %s] --backup-dir: this node does not hold the owner key (%s), which a backup needs: no backups are made here\n", me.c_str(), okey.c_str()); return; }
      const std::vector<std::string> drives = split_commas(o_.backup_dir); const double every = std::max(0.0005, o_.backup_every_h) * 3600; double retry_at = 0;
      fprintf(stderr, "[worker %s] scheduled backups: every %.4g h to %s (keeping the newest %d), verified after each\n", me.c_str(), o_.backup_every_h, o_.backup_dir.c_str(), o_.backup_keep); fflush(stderr);
      for (;;) {
        for (int i = 0; i < (every < 600 ? 10 : 120); i++) { { std::lock_guard<std::mutex> lk(trmu_); if (shutting_down_) return; } std::this_thread::sleep_for(std::chrono::milliseconds(500)); }
        const double wall = (double)std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        double last = 0; { std::ifstream f(stamp); f >> last; }
        if (wall - last < every || wall < retry_at) continue;
        std::string http; { std::lock_guard<std::mutex> lk(lmu_); http = leader_http_; } if (http.empty()) continue;
        char nm[64]; const time_t tt = (time_t)wall; struct tm tmv; os::local_time(tt, &tmv); strftime(nm, sizeof nm, "synczero-backup-%Y%m%d-%H%M%S", &tmv);
        std::vector<std::string> a = {"backup"}; a.insert(a.end(), drives.begin(), drives.end()); a.insert(a.end(), {"--name", nm, "--master", http, "--owner-key", okey}); if (o_.backup_corpus) a.push_back("--corpus");
        fprintf(stderr, "[worker %s] backup %s: started (training is paused while the model is copied)\n", me.c_str(), nm); fflush(stderr);
        int rc = backup_run(a, logf); bool good = false;
        if (rc == 0) {   // (the drives are used one after the other, as each fills: verify the ones that hold a volume of this backup)
          std::vector<std::string> v = {"backup", "--verify"}; for (auto& d : drives) if (fs::exists(d + "/" + nm + "/volume.txt")) v.push_back(d); v.insert(v.end(), {"--name", nm}); good = v.size() > 3 && backup_run(v, logf) == 0; }
        if (good) { { std::ofstream f(stamp + ".tmp"); f << (long)wall << "\n"; } os::rename(stamp + ".tmp", stamp); const int gone = prune_backups(drives, std::max(1, o_.backup_keep)); retry_at = 0;
          fprintf(stderr, "[worker %s] backup %s: done and verified%s\n", me.c_str(), nm, gone ? (", " + std::to_string(gone) + " older one(s) removed").c_str() : ""); }
        else { retry_at = wall + 3600; fprintf(stderr, "[worker %s] backup %s FAILED (exit %d; see %s): the older backups are kept, next try in an hour\n", me.c_str(), nm, rc, logf.c_str()); }
        fflush(stderr);
      }
    }).detach();
  }
  void stop_trainer_for_shutdown(int wait_s) {
    { const long b = backup_pid_.load(); if (b > 0) os::stop(b); }   // a backup that is running ends with the node   // the trainer ends with a final snapshot, while this node (and the others) still work
    pid_t child; { std::lock_guard<std::mutex> lk(trmu_); shutting_down_ = true; child = trainer_pid_; }
    if (child <= 0) return;
    os::stop(child); fprintf(stderr, "[worker %s] stopping: the trainer ends with a final snapshot first\n", net::disp(o_.name).c_str()); fflush(stderr);
    for (int i = 0; i < wait_s * 10; i++) { if (os::reap(child)) return; usleep(100000); }
    os::kill_hard(child);
  }
  void install_stop_handler() {   // SIGTERM / SIGINT end a node cleanly: first the trainer it runs (with its final snapshot), then the node. One thread takes the signal (src/signals.hpp): no worker thread is interrupted.
    sig::on_stop([this] { if (fwd_) fwd_->stop(); stop_trainer_for_shutdown(180); os::flush_pending(); fflush(stdout); fflush(stderr); _exit(0); });
  }
  std::string node_assertion(const std::string& conn) { return auth::make_assertion(node_key_, o_.name, conn); }   // X-Swarm-Node value for a request from this machine
  void lock_dir() {   // one worker per data directory: two would corrupt each other's shards. The open descriptor holds the lock for the life of the process.
    lock_fd_ = ::open((o_.dir + "/worker.lock").c_str(), O_CREAT | O_RDWR, 0644);
    if (lock_fd_ >= 0 && os::lock_exclusive(lock_fd_) == os::Lock::Busy) {
      fprintf(stderr, "error: another worker is already using %s - a second worker on this machine needs its own --dir\n", o_.dir.c_str()); exit(1); }
  }
  void identity() {   // a random 128-bit ID, generated once and kept: a restart is the same node and finds its shards again
    if (!o_.name.empty()) return;
    const std::string p = o_.dir + "/worker.id"; std::string id; { std::ifstream f(p); f >> id; }
    if (!net::is_node_id(id)) {   // missing or malformed: make a new one
      id = net::random_id();
      { std::ofstream f(p + ".tmp"); f << id << "\n"; } os::rename(p + ".tmp", p);
      printf("[worker] new identity %s - kept in %s; it is how the swarm recognises this machine and the shards on it\n", id.c_str(), p.c_str());
    }
    o_.name = id;
  }
  static std::string fmt(size_t b) { if (!b) return "unlimited"; char t[32]; snprintf(t, 32, b >= (1u << 30) ? "%.1f GiB" : "%.0f MiB", b >= (1u << 30) ? b / 1073741824.0 : b / 1048576.0); return t; }
  // The weight cache gets whatever the quota leaves after the KV caches and a scratch reserve: it shrinks
  // as sessions allocate KV and grows back when they end.
  size_t weight_cap_for(size_t kv) const { if (!o_.ram_quota) return (size_t)1 << 62; const size_t tr = ram_train_.load(); return o_.ram_quota > reserve_ + kv + tr ? o_.ram_quota - reserve_ - kv - tr : 0; }   // training state kept in RAM comes off the weight cache
  size_t weight_cap() const { return weight_cap_for(kv_bytes_.load()); }
  static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
  static size_t rss_bytes() { return os::rss_bytes(); }
  static void sync_drop(const std::string& p) { if (os::lazy_flush()) return; int fd = ::open(p.c_str(), O_RDONLY); if (fd < 0) return; os::sync_data(fd); os::drop_file_cache(fd); ::close(fd); }  // the disk tier must not secretly live in the page cache (Windows: SYNCZERO_LAZY_FLUSH=1 flushes in the background instead, see os::flush_later)
  static std::string read_nocache(const std::string& p) {
    int fd = ::open(p.c_str(), O_RDONLY); if (fd < 0) return {};
    std::string d(os::file_size(fd), '\0');
    for (size_t o = 0; o < d.size();) { long n = os::pread_n(fd, &d[o], d.size() - o, o); if (n <= 0) { d.clear(); break; } o += n; }
    os::drop_file_cache(fd); ::close(fd); return d;
  }

  // The optimizer state of a shard read straight into its two vectors (no copy of the file in between); false if it is not what it should be.
  static bool read_opt(const std::string& p, size_t nf, long& t, std::vector<float>& m, std::vector<float>& v) {
    int fd = ::open(p.c_str(), O_RDONLY); if (fd < 0) return false; bool ok = os::file_size(fd) == 24 + 8 * nf; char hdr[24]; uint64_t tt = 0, n = 0;
    auto all = [&](void* d, size_t len, size_t at) { for (size_t o = 0; o < len;) { long k = os::pread_n(fd, (char*)d + o, len - o, at + o); if (k <= 0) return false; o += (size_t)k; } return true; };
    if (ok) ok = all(hdr, 24, 0) && memcmp(hdr, "SWOPT001", 8) == 0;
    if (ok) { memcpy(&tt, hdr + 8, 8); memcpy(&n, hdr + 16, 8); ok = n == nf; }
    if (ok) { m.resize(nf); v.resize(nf); ok = all(m.data(), nf * 4, 24) && all(v.data(), nf * 4, 24 + nf * 4); t = (long)tt; }
    os::drop_file_cache(fd); ::close(fd); return ok;
  }

  // ---- write budget (docs/DESIGN.md, "Write endurance") -------------------------------------------------------------------------------------
  // Every byte this worker writes to its data directory is counted in hourly buckets (kept across restarts in <dir>/writes.txt). DEFERRABLE writes - the
  // periodic snapshots - are refused once the last 24 hours reached the budget; ESSENTIAL ones (repair copies, the final snapshot, restore, settling the
  // RAM state, init, growth) always happen and are counted, because losing data or redundancy to save wear is the worse trade. The default budget
  // comes from the media type of the data directory: conservative on an SSD, generous on a hard disk.
  std::mutex wmu_; std::map<long, size_t> wbuckets_; size_t write_budget_ = 0; std::string media_ = "unknown"; double wsaved_ = 0; bool wdirty_ = false;
  static long hour_now() { return (long)std::chrono::duration_cast<std::chrono::hours>(std::chrono::system_clock::now().time_since_epoch()).count(); }
  static std::string media_of(const std::string& dir) {   // "ssd", "hdd" or "unknown" (network file systems, tmpfs, ...)
#ifdef __linux__
    struct stat st{}; if (stat(dir.c_str(), &st) != 0) return "unknown";
    const std::string b = "/sys/dev/block/" + std::to_string(major(st.st_dev)) + ":" + std::to_string(minor(st.st_dev));
    for (const char* rel : {"/queue/rotational", "/../queue/rotational"}) { std::ifstream f(b + rel); int r; if (f >> r) return r ? "hdd" : "ssd"; }
    return "unknown";
#else
    (void)dir; return "ssd";   // (not asked of the system yet: most computers that run Windows have a solid-state disk)
#endif
  }
  size_t written_24h() {
    std::lock_guard<std::mutex> lk(wmu_); const long h = hour_now(); size_t t = 0;
    for (auto it = wbuckets_.begin(); it != wbuckets_.end();) { if (it->first <= h - 24) it = wbuckets_.erase(it); else { t += it->second; ++it; } }
    return t;
  }
  void note_written(size_t n) { std::lock_guard<std::mutex> lk(wmu_); wbuckets_[hour_now()] += n; wdirty_ = true; }
  std::string write_budget_check(size_t n, bool essential) {   // "" = go ahead
    if (!write_budget_ || essential) return "";
    const size_t w = written_24h();
    return w + n > write_budget_ ? "write budget used up (" + fmt(w) + " written in the last 24 h, budget " + fmt(write_budget_) + "): deferred" : "";
  }
  void writes_load() { std::ifstream f(o_.dir + "/writes.txt"); long h; size_t b; std::lock_guard<std::mutex> lk(wmu_); while (f >> h >> b) wbuckets_[h] += b; }
  void writes_save(bool force = false) {
    std::lock_guard<std::mutex> lk(wmu_); if (!wdirty_ || (!force && now_s() - wsaved_ < 10)) return;
    const std::string p = o_.dir + "/writes.txt"; { std::ofstream f(p + ".tmp"); for (auto& [h, b] : wbuckets_) f << h << ' ' << b << "\n"; } std::error_code ec; os::rename(p + ".tmp", p, ec); wsaved_ = now_s(); wdirty_ = false;
  }
  void init_write_budget() {
    media_ = media_of(o_.dir); write_budget_ = o_.write_budget >= 0 ? (size_t)o_.write_budget : (media_ == "hdd" ? (size_t)500e9 : (size_t)50e9);
    writes_load();
  }

  // ---- RAM-resident training state (docs/DESIGN.md, "Write endurance") ---------------------------------------------------------------------
  // While a shard is trained, its working files (.bin .opt .ver and the staged .next files) live in a RAM-backed directory: path() resolves
  // there for such shards, so stage, commit, version, replication and the heartbeat inventory work unchanged but nothing is written to disk per
  // step. Durability = the replicas' RAM plus SNAPSHOT SETS the trainer asks for every N steps: <shard>.s<step>.bin/.opt/.meta on disk (the .meta
  // is written last: a set is complete only with it). After a reboot the trainer restores the newest set that every shard has (TRESTORE).
  std::mutex rmu_; std::set<std::string> ramset_; std::string ramdir_; std::atomic<bool> ram_active_{false}; std::atomic<size_t> ram_train_{0};
  std::string dpath(const std::string& s, const std::string& ext) { return o_.dir + "/shards/" + s + ext; }   // the disk copy, whatever the mode
  long disk_version(const std::string& s) { std::ifstream f(dpath(s, ".ver")); long v; return (f >> v) ? v : -1; }
  // What a cache key stands for. "name": the shard's live DISK copy (serving never reads the RAM working state); "name#t": the TRAINING state (the RAM copy
  // while the shard is in RAM mode); "name@E": the model of version E (an EPOCH: the live disk copy if that is its version, otherwise the snapshot set that
  // holds it), which is what lets the model be served while training goes on.
  std::string cache_path(const std::string& key) {
    const auto hash = key.find('#'); if (hash != std::string::npos) return path(key.substr(0, hash), ".bin");
    const auto at = key.find('@'); if (at == std::string::npos) return dpath(key, ".bin");
    const std::string sh = key.substr(0, at); const long E = atol(key.c_str() + at + 1);
    if (q8::is_epoch(E)) return q8path(sh, q8::epoch_version(E));   // the int8 copy of that version
    if (disk_version(sh) == E) return dpath(sh, ".bin");
    for (auto& [n, st, v] : snap_list()) if (n == sh && v == E) return dpath(sh, ".s" + std::to_string(st) + ".bin");
    return dpath(sh, ".no-such-epoch");   // the load fails with a clear error
  }
  // ---- the int8 copy of a shard (src/quant.hpp; docs/DESIGN.md, "int8 serving") ------------------------------------------------------------------------------------------------------
  // Training and the audits stay float32. For serving, a node makes - in the background, a few seconds after a shard's live copy changes version - <shard>.v<version>.q8: the same tensors, except that the
  // matrices of a block (wqkv wo w1 w3 w2) and lm_head are int8 with a scale per column. The bytes are a function of the float shard alone, so every replica makes the same file; nodes tell the leader
  // about it as the epoch (version | kEpochBit), and the leader serves the model from it when every shard has one (Master::update_epoch_locked). The newest three are kept.
  std::string q8path(const std::string& s, long v) { return dpath(s, ".v" + std::to_string(v) + ".q8"); }
  std::mutex q8mu_; std::map<std::string, std::set<long>> q8_have_; std::atomic<bool> q8_busy_{false}; bool q8_scanned_ = false;
  bool q8_enabled() const { static const bool off = getenv("SYNCZERO_NO_INT8") != nullptr; return !off; }
  void q8_scan() {   // (once) the copies a former run left
    std::lock_guard<std::mutex> lk(q8mu_); if (q8_scanned_) return; q8_scanned_ = true; std::error_code ec;
    for (auto& e : fs::directory_iterator(o_.dir + "/shards", ec)) if (e.path().extension() == ".q8") { const std::string st = e.path().stem().string(); const size_t d = st.rfind(".v"); if (d == std::string::npos) continue; q8_have_[st.substr(0, d)].insert(atol(st.c_str() + d + 2)); }
  }
  std::vector<long> q8_versions(const std::string& s) { std::lock_guard<std::mutex> lk(q8mu_); auto it = q8_have_.find(s); return it == q8_have_.end() ? std::vector<long>() : std::vector<long>(it->second.begin(), it->second.end()); }
  static bool q8_matrix(const std::string& name, const std::vector<uint32_t>& shape) {
    if (shape.size() != 2) return false; if (name == "lm_head") return true;
    const size_t dot = name.find('.'); if (dot == std::string::npos) return false; std::string part = name.substr(dot + 1); if (part.size() > 3 && part[0] == 'e' && isdigit((unsigned char)part[1])) part = part.substr(part.find('.') + 1);   // an expert's matrix ("e3.w1") is quantized like the dense one; the router (a [d, E] matrix) stays float
    return part == "wqkv" || part == "wo" || part == "w1" || part == "w2" || part == "w3";
  }
  // The file image of the int8 copy of the float shard file `src` ("" if the shard has nothing to quantize: the embeddings; they are served from the float file).
  static std::string q8_image(const std::string& src) {
    WeightStore ws; ws.open(src, false); std::vector<TensorSpec> specs; std::map<std::string, std::vector<float>> tmp; bool any = false;
    for (auto& n : ws.names()) {
      const auto sh = ws.shape(n);
      if (q8_matrix(n, sh)) {
        const int K = (int)sh[0], N = (int)sh[1]; std::vector<int8_t> q(q8::qbytes(K, N)); std::vector<float> sc(q8::sfloats(N)); q8::quantize(ws.data(n), K, N, q.data(), sc.data());
        std::vector<float> qf(q8::qfloats(K, N)); memcpy(qf.data(), q.data(), q.size());
        specs.push_back({n + ".q", {(uint32_t)qf.size()}}); specs.push_back({n + ".s", {(uint32_t)sc.size()}}); tmp[n + ".q"] = std::move(qf); tmp[n + ".s"] = std::move(sc); any = true;
      } else { specs.push_back({n, sh}); tmp[n].assign(ws.data(n), ws.data(n) + ws.numel(n)); }
    }
    if (!any) return "";
    return WeightStore::build(specs, [&](const std::string& n) { return tmp.at(n).data(); });
  }
  bool q8_make(const std::string& s, long v) {
    if (!q8::version_ok(v)) return false;   // (past 2^30 versions the int8 flag would be ambiguous)
    std::string img; try { img = q8_image(dpath(s, ".bin")); } catch (std::exception&) { return false; }
    if (disk_version(s) != v) return false;   // the live copy moved on while we were reading it: next time
    std::error_code ec;
    if (img.empty()) { fs::remove(q8path(s, v), ec); if (os::hard_link(dpath(s, ".bin"), q8path(s, v)) != 0) return false; }   // nothing to quantize: the same file (a hard link costs nothing)
    else {
      { std::lock_guard<std::mutex> lk(mu_); if (o_.disk_quota && used() + img.size() > o_.disk_quota) return false; }
      if (!write_budget_check(img.size(), false).empty()) return false;
      if (!write_atomic(q8path(s, v), img).empty()) return false;
    }
    { std::lock_guard<std::mutex> lk(q8mu_); auto& h = q8_have_[s]; h.insert(v); while (h.size() > 3) { const long old = *h.begin(); h.erase(h.begin()); fs::remove(q8path(s, old), ec); cache_.invalidate(s + "@" + std::to_string(q8::epoch_of(old))); } }
    return true;
  }
  void q8_forget(const std::string& s) {   // the shard is gone from this node: so are its int8 copies
    std::vector<long> vs; { std::lock_guard<std::mutex> lk(q8mu_); auto it = q8_have_.find(s); if (it != q8_have_.end()) { vs.assign(it->second.begin(), it->second.end()); q8_have_.erase(it); } }
    std::error_code ec; for (long v : vs) fs::remove(q8path(s, v), ec);
  }
  std::map<std::string, std::pair<long, double>> q8_seen_;   // per shard: the version last seen and since when (an int8 copy is made only of a shard that has kept its version for 4 s: the trainer holds still for the int8 snapshot)
  void q8_tick() {   // from the once-a-second loop: quantize what has no int8 copy yet (one thread at a time)
    if (!q8_enabled() || q8_busy_.exchange(true)) return;
    std::thread([this] {
      try { q8_scan(); std::set<std::string> sh; { std::lock_guard<std::mutex> lk(mu_); sh = present_shards(); }
        for (auto& s : sh) { long v; { std::lock_guard<std::mutex> lk(mu_); v = disk_version(s); } if (v < 0) continue;
          { std::lock_guard<std::mutex> lk(q8mu_); if (q8_have_[s].count(v)) continue; }
          { const double t = (double)std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); std::lock_guard<std::mutex> lk(q8mu_); auto& sn = q8_seen_[s]; if (sn.first != v) { sn = {v, t}; continue; } if (t - sn.second < 4) continue; }
          q8_make(s, v); } } catch (std::exception&) {}
      q8_busy_ = false;
    }).detach();
  }
  // The files at path(s, ...) changed. In RAM mode that is the training state only: the disk copies and snapshot sets, which serving reads, are untouched and
  // stay cached (a training step must not throw the served model out of the cache). Otherwise every key of the shard goes.
  void invalidate_state(const std::string& s) {
    bool ram; { std::lock_guard<std::mutex> lk(rmu_); ram = ramset_.count(s) > 0; }
    if (ram) cache_.invalidate(s + "#t"); else cache_.invalidate_family(s);
  }
  bool epoch_available(const std::string& shard, long e) {   // this node can read `shard` at version e (live copy or snapshot set, or its int8 copy)
    if (q8::is_epoch(e)) { std::error_code ec; return fs::exists(q8path(shard, q8::epoch_version(e)), ec); }
    if (disk_version(shard) == e) return true;
    for (auto& [n, st, v] : snap_list()) if (n == shard && v == e) return true;
    return false;
  }
  // Why a shard could not be acquired. A version this node no longer holds is a distinct, harmless answer ("noepoch <shard> <version>"): the master corrects
  // its view of the node and plans another route; it is not a failure of the node.
  std::string acquire_err(const std::string& err, const std::string& shard, long epoch) {
    return epoch >= 0 && !epoch_available(shard, epoch) ? "noepoch " + shard + " " + std::to_string(epoch) : err;
  }
  std::set<long> epochs_in_use() { std::set<long> r; std::lock_guard<std::mutex> lk(smu_); for (auto& [id, sp] : sess_) if (sp->epoch >= 0) r.insert(sp->epoch); return r; }
  std::string path(const std::string& s, const char* ext) {
    { std::lock_guard<std::mutex> lk(rmu_); if (!ramdir_.empty() && ramset_.count(s)) return ramdir_ + "/" + s + ext; }
    return o_.dir + "/shards/" + s + ext;
  }
  std::string ram_default_dir() const {   // keyed by the DATA DIRECTORY: a RAM state can only ever be adopted by the directory it belongs to
    if (!o_.ram_dir.empty()) return o_.ram_dir;
    char h[32]; snprintf(h, sizeof h, "%012llx", (unsigned long long)(std::hash<std::string>{}(fs::absolute(o_.dir).string()) & 0xffffffffffffull)); return os::ram_root() + "/synczero-" + h;
  }
  std::atomic<double> last_train_{0};
  bool ram_ready() {   // callers hold mu_
    if (!ramdir_.empty()) return true;
#ifdef __linux__
    const std::string d = ram_default_dir(); std::error_code ec; fs::create_directories(d, ec); if (ec) return false;
    struct statfs sf{}; if (statfs(d.c_str(), &sf) != 0) return false;
    if (o_.ram_dir.empty() && sf.f_type != 0x01021994 && sf.f_type != 0x858458f6) return false;   // not tmpfs/ramfs: the point is RAM, never a disk directory
#else
    if (o_.ram_dir.empty()) return false;   // no tmpfs here: the working state of training stays in ordinary files (a directory on a disk would defeat the point of the RAM mode); --ram-dir names a RAM disk if there is one
    const std::string d = o_.ram_dir; std::error_code ec; fs::create_directories(d, ec); if (ec) return false;
#endif
    { std::ofstream f(d + "/owner"); f << fs::absolute(o_.dir).string() << "\n"; }
    ramdir_ = d; return true;
  }
  size_t ram_bytes() { size_t t = 0; std::error_code ec; if (!ramdir_.empty()) for (auto& e : fs::directory_iterator(ramdir_, ec)) if (e.is_regular_file(ec)) t += e.file_size(ec); return t; }
  void ram_account() { ram_train_ = ram_bytes(); }
  // A training step allocates and frees buffers as big as the shards (gradients, activations, the moments of an update). glibc keeps what it freed in its arenas, so without
  // this a node that has trained for a while holds on to the peak of its working set for ever (measured: ~200 MB resident on an idle node whose shards are 28 MB).
  // Ten seconds after the last training command (SYNCZERO_TRIM_IDLE_S) the free memory goes back to the operating system.
  std::atomic<bool> trim_needed_{false};
  void trim_idle() {
    static const double idle = [] { const char* e = getenv("SYNCZERO_TRIM_IDLE_S"); const double x = e ? atof(e) : 0; return x > 0 ? x : 10.0; }();
    if (!(trim_needed_.load() && now_s() - last_train_.load() > idle && trim_needed_.exchange(false))) return;
    static const bool dbg = getenv("SYNCZERO_DEBUG_MEM") != nullptr; const os::HeapInfo b = os::heap_info();
    os::heap_trim();
    if (dbg) { const os::HeapInfo a = os::heap_info(); fprintf(stderr, "[worker %s] heap before trim: in use %.1f MB, free in arenas %.1f MB, mmapped %.1f MB | after: in use %.1f MB, free %.1f MB, mmapped %.1f MB | resident %.1f MB\n", net::disp(o_.name).c_str(),
                                       b.uordblks / 1048576.0, b.fordblks / 1048576.0, b.hblkhd / 1048576.0, a.uordblks / 1048576.0, a.fordblks / 1048576.0, a.hblkhd / 1048576.0, rss_bytes() / 1048576.0); }
  }
  void ram_rebuild() {   // a restarted worker keeps its RAM state (tmpfs outlives the process; a reboot clears it)
    const std::string d = ram_default_dir(); std::error_code ec; if (!fs::is_directory(d, ec)) return;
    { std::ifstream f(d + "/owner"); std::string who; std::getline(f, who); if (who != fs::absolute(o_.dir).string()) return; }   // not ours
    ramdir_ = d; std::set<std::string> have_;
    for (auto& e : fs::directory_iterator(d, ec)) if (e.path().extension() == ".ver") have_.insert(e.path().stem().string());
    for (auto& e : fs::directory_iterator(d, ec)) { const std::string n = e.path().filename().string(); if (n == "owner") continue; if (!have_.count(n.substr(0, n.find('.'))) || e.path().extension() == ".tmp" || e.path().extension() == ".next") fs::remove(e.path(), ec); }
    { std::lock_guard<std::mutex> lk(rmu_); ramset_ = have_; } ram_active_ = !have_.empty(); ram_account();
  }
  std::string ram_enter(const std::string& s) {   // callers hold mu_; "ram", "disk" (cannot: fall back to per-step disk commits) or "missing"
    { std::lock_guard<std::mutex> lk(rmu_); if (ramset_.count(s)) return "ram"; }
    if (!have(s)) return "missing";
    if (!ram_ready()) return "disk";
    std::error_code ec; const size_t w = fs::file_size(dpath(s, ".bin"), ec), o = fs::exists(dpath(s, ".opt")) ? fs::file_size(dpath(s, ".opt"), ec) : 2 * w, need = 2 * (w + o);   // live + the staged update next to it
    { std::error_code sec; const auto sp = fs::space(ramdir_, sec); if (sec || (size_t)sp.available < need) return "disk"; }
    if (o_.ram_quota && ram_train_.load() + need > o_.ram_quota * 6 / 10) return "disk";   // leave the weight cache and the KV caches their room
    for (const char* e : {".bin", ".opt", ".ver"}) if (fs::exists(dpath(s, e))) { fs::copy_file(dpath(s, e), ramdir_ + "/" + s + e, fs::copy_options::overwrite_existing, ec); if (ec) return "disk"; }   // .ver last
    { std::lock_guard<std::mutex> lk(rmu_); ramset_.insert(s); } ram_active_ = true; cache_.invalidate_family(s); return "ram";
  }
  void ram_settle() {   // no training for a while: the RAM state goes to disk and this node is an ordinary one again (a worker that missed the end of a run must not keep a stale RAM state)
    if (!ram_active_ || o_.ram_idle_s <= 0 || now_s() - last_train_.load() < o_.ram_idle_s) return;
    std::lock_guard<std::mutex> tl(tmu_); std::lock_guard<std::mutex> lk(mu_);
    std::set<std::string> mine; { std::lock_guard<std::mutex> rl(rmu_); mine = ramset_; }
    for (auto& s : mine) {
      const std::string w = read_nocache(path(s, ".bin")), o = fs::exists(path(s, ".opt")) ? read_nocache(path(s, ".opt")) : ""; const long v = version(s);
      if (w.empty() || v < 0 || !write_atomic(dpath(s, ".bin"), w).empty() || (!o.empty() && !write_atomic(dpath(s, ".opt"), o).empty())) { fprintf(stderr, "[worker] settling the RAM state of %s failed; it stays in RAM\n", s.c_str()); last_train_ = now_s(); return; }
      if (o.empty()) remove_file(dpath(s, ".opt"));
      { std::ofstream f(dpath(s, ".ver.tmp")); f << v << "\n"; } os::rename(dpath(s, ".ver.tmp"), dpath(s, ".ver"));
    }
    ram_drop_all(); clear_staged(); last_train_ = now_s();
    fprintf(stderr, "[worker %s] no training for %d s: the RAM state of %zu shards was written to disk\n", net::disp(o_.name).c_str(), o_.ram_idle_s, mine.size());
  }
  void ram_adopt(const std::string& s) { if (!ram_ready()) return; std::lock_guard<std::mutex> lk(rmu_); ramset_.insert(s); }   // a replica healed during RAM mode lands in RAM too
  void ram_forget(const std::string& s) {
    std::lock_guard<std::mutex> lk(rmu_); std::error_code ec;
    if (!ramdir_.empty()) for (const char* e : {".bin", ".opt", ".ver", ".bin.next", ".opt.next", ".stg.next"}) fs::remove(ramdir_ + "/" + s + e, ec);
    ramset_.erase(s);
  }
  void ram_drop_all() {
    std::set<std::string> v; { std::lock_guard<std::mutex> lk(rmu_); v = ramset_; } for (auto& s : v) { ram_forget(s); cache_.invalidate_family(s); }
    ram_active_ = false; ram_account();
    if (o_.ram_dir.empty() && !ramdir_.empty()) { std::lock_guard<std::mutex> lk(rmu_); std::error_code ec; fs::remove_all(ramdir_, ec); ramdir_.clear(); }   // our own default directory goes away with its content
  }
  std::set<std::string> present_shards() {   // every shard this node holds: disk copies and RAM-only ones
    std::set<std::string> r; for (auto& e : fs::directory_iterator(o_.dir + "/shards")) if (e.path().extension() == ".bin") r.insert(e.path().stem().string());
    { std::lock_guard<std::mutex> lk(rmu_); r.insert(ramset_.begin(), ramset_.end()); } return r;
  }
  // Snapshot sets: <shard>.s<step>.bin / .opt / .meta ("<version> <step> <has opt>"), the meta last.
  std::string snap_write(long step, std::string& done, bool essential) {
    std::set<std::string> mine; { std::lock_guard<std::mutex> lk(rmu_); mine = ramset_; }
    { size_t need = 0; for (auto& s : mine) { std::error_code ec; need += fs::file_size(path(s, ".bin"), ec) + (fs::exists(path(s, ".opt")) ? fs::file_size(path(s, ".opt"), ec) : 0); }
      const std::string be = write_budget_check(need, essential); if (!be.empty()) return be; }
    for (auto& s : mine) {
      const std::string w = read_nocache(path(s, ".bin")), o = fs::exists(path(s, ".opt")) ? read_nocache(path(s, ".opt")) : ""; const long v = version(s);
      if (w.empty() || v < 0) return "cannot read shard " + s;
      if (o_.disk_quota && used() + w.size() + o.size() > o_.disk_quota) return "quota exceeded (snapshot)";
      const std::string base = dpath(s, ".s" + std::to_string(step)); std::string err;
      if (!(err = write_atomic(base + ".bin", w)).empty()) return err;
      if (!o.empty() && !(err = write_atomic(base + ".opt", o)).empty()) return err;
      if (!(err = write_atomic(base + ".meta", std::to_string(v) + " " + std::to_string(step) + " " + (o.empty() ? "0" : "1") + "\n")).empty()) return err;
      cache_.invalidate(s + "@" + std::to_string(v));   // a cached "shard@version" from an earlier set of the same version (a replayed run) must not shadow this one
      done += (done.empty() ? "" : " ") + s;
    }
    return "";
  }
  std::vector<std::tuple<std::string, long, long>> snap_list() {   // complete sets: (shard, step, version)
    std::vector<std::tuple<std::string, long, long>> r;
    for (auto& e : fs::directory_iterator(o_.dir + "/shards")) {
      if (e.path().extension() != ".meta") continue;
      const std::string st = e.path().stem().string(); const size_t d = st.rfind(".s"); if (d == std::string::npos) continue;
      long v = 0, step = 0; int hasopt = 0; { std::ifstream f(e.path()); if (!(f >> v >> step >> hasopt)) continue; }
      if (!fs::exists(dpath(st, ".bin")) || (hasopt && !fs::exists(dpath(st, ".opt")))) continue;
      r.emplace_back(st.substr(0, d), step, v);
    }
    return r;
  }
  // Delete every set older than `below`, except those a live session is pinned to and, with grace_s, those younger than that: the master's view of this node
  // is a heartbeat old, so a set it has just decided to serve must not vanish under it.
  int snap_gc(long below, long grace_s = 0) {   // returns how many old sets it had to keep (pinned by a session or too young): they go later (snap_gc_pending)
    const auto listed = snap_list(); std::set<long> removed;
    std::error_code ec; std::set<long> keep, kept_old; { const auto inuse = epochs_in_use(); for (auto& [sn, st, v] : snap_list()) if (inuse.count(v)) keep.insert(st); }
    if (grace_s > 0) {
      const auto t_now = fs::file_time_type::clock::now();
      for (auto& e : fs::directory_iterator(o_.dir + "/shards", ec)) {
        if (e.path().extension() != ".meta") continue;
        const std::string st = e.path().stem().string(); const size_t d2 = st.rfind(".s"); if (d2 == std::string::npos) continue;
        std::error_code ec2; const auto age = t_now - fs::last_write_time(e.path(), ec2); if (!ec2 && age < std::chrono::seconds(grace_s)) keep.insert(atol(st.c_str() + d2 + 2));
      }
    }
    for (auto& e : fs::directory_iterator(o_.dir + "/shards", ec)) {
      const std::string n = e.path().filename().string(), st = e.path().stem().string(); const size_t d = n.find(".s"); if (d == std::string::npos || d + 2 >= n.size() || !isdigit((unsigned char)n[d + 2])) continue;
      const std::string ext = e.path().extension().string(); if (ext != ".bin" && ext != ".opt" && ext != ".meta") continue;
      const size_t d2 = st.rfind(".s"); if (d2 == std::string::npos) continue;
      const long step_ = atol(st.c_str() + d2 + 2);
      if (step_ < below) { if (keep.count(step_)) kept_old.insert(step_); else { fs::remove(e.path(), ec); removed.insert(step_); } }
    }
    // A set that is gone cannot be asked for again: the weights cached for its version (key "shard@version") are garbage. (Without this every version that was ever served stays
    // in memory until the quota is full.)
    for (auto& [sn, st, v] : listed) if (removed.count(st) && !keep.count(st)) cache_.invalidate(sn + "@" + std::to_string(v));
    return (int)kept_old.size();
  }
  std::atomic<long> snap_floor_{0}, snap_grace_{0}; std::atomic<bool> snap_pending_{false};
  void snap_gc_pending() {   // sets that were kept for a session or for a grace period are deleted once that is over
    if (!snap_pending_) return;
    std::lock_guard<std::mutex> lk(mu_); snap_pending_ = snap_gc(snap_floor_, snap_grace_) > 0;
  }
  // `dst` becomes another name of `src`: no byte is written (a copy only if the file system cannot link). The new name replaces the old one atomically.
  std::string link_replace(const std::string& src, const std::string& dst) {
    const std::string tmp = dst + ".lnk"; std::error_code ec; fs::remove(tmp, ec);
    if (os::hard_link(src, tmp) == 0) { os::rename(tmp, dst, ec); return ec ? "cannot replace " + dst : ""; }
    const std::string data = read_nocache(src); if (data.empty()) return "cannot read " + src;
    return write_atomic(dst, data);
  }
  // Publish = promote: the snapshot set of `step` becomes the live disk copy of the shard, by hard links (the live name and the set name are the same file; nothing is
  // written). The live copy it replaces is first kept as a set of its own (also links) unless a set already holds that version, so a session pinned to it can still be
  // served. Snapshots are never modified in place and every other writer replaces files by rename, so sharing the file is safe. Callers hold mu_.
  std::string promote_one(const std::string& s, long step, long v, bool hasopt, bool keep_old) {
    const std::string base = dpath(s, ".s" + std::to_string(step)); std::string err; const long oldv = disk_version(s);
    if (oldv == v && fs::exists(dpath(s, ".bin"))) return "";   // already live
    if (keep_old && oldv >= 0 && fs::exists(dpath(s, ".bin"))) {
      bool held = false; for (auto& [n, st2, v2] : snap_list()) if (n == s && v2 == oldv) held = true;
      const std::string ob = dpath(s, ".s" + std::to_string(oldv));
      if (!held && !fs::exists(ob + ".meta") && !fs::exists(ob + ".bin")) {   // (a set of that name that is not this version: do not touch it)
        std::error_code ec; const bool oo = fs::exists(dpath(s, ".opt"));
        if (os::hard_link(dpath(s, ".bin"), ob + ".bin") == 0 && (!oo || os::hard_link(dpath(s, ".opt"), ob + ".opt") == 0))
          write_atomic(ob + ".meta", std::to_string(oldv) + " " + std::to_string(oldv) + " " + (oo ? "1" : "0") + "\n");
        else { fs::remove(ob + ".bin", ec); fs::remove(ob + ".opt", ec); }
      }
    }
    if (hasopt) { if (!(err = link_replace(base + ".opt", dpath(s, ".opt"))).empty()) return err; } else remove_file(dpath(s, ".opt"));
    if (!(err = link_replace(base + ".bin", dpath(s, ".bin"))).empty()) return err;
    { std::ofstream f(dpath(s, ".ver.tmp")); f << v << "\n"; } os::rename(dpath(s, ".ver.tmp"), dpath(s, ".ver"));   // the version file last: it is what makes the copy visible as that version
    cache_.invalidate(s); return "";
  }
  std::string snap_promote(long step, std::string& done) {
    for (auto& [s, st, v] : snap_list()) {
      if (st != step) continue;
      std::string err = promote_one(s, st, v, fs::exists(dpath(s, ".s" + std::to_string(st) + ".opt")), true); if (!err.empty()) return err;
      done += (done.empty() ? "" : " ") + s;
    }
    return "";
  }
  std::string snap_restore(long step, std::string& done) {   // make the snapshot of `step` the live disk state and leave RAM mode (step < 0: just leave)
    std::set<std::string> ramv; { std::lock_guard<std::mutex> lk(rmu_); ramv = ramset_; }
    for (auto& [s, st, v] : snap_list()) {
      if (st != step) continue;
      { std::error_code ec; if (fs::file_size(dpath(s, ".s" + std::to_string(st) + ".bin"), ec) == 0 || ec) return "snapshot of " + s + " is unreadable"; }
      const std::string err = promote_one(s, st, v, fs::exists(dpath(s, ".s" + std::to_string(st) + ".opt")), false); if (!err.empty()) return err;
      cache_.invalidate_family(s); done += (done.empty() ? "" : " ") + s;
    }
    ram_drop_all(); clear_staged(); for (auto& s : ramv) cache_.invalidate_family(s);
    return "";
  }
  long version(const std::string& s) { std::ifstream f(path(s, ".ver")); long v; return (f >> v) ? v : -1; }
  bool have(const std::string& s) { return version(s) >= 0 && fs::exists(path(s, ".bin")); }
  size_t used(const std::string& except = "") {   // all files of all shards (weights, optimizer state, staged updates), except those of `except`; a file with several names counts once
    size_t t = 0; std::set<std::pair<dev_t, ino_t>> seen;
    for (auto& e : fs::directory_iterator(o_.dir + "/shards")) {
      if (!e.is_regular_file() || e.path().extension() == ".ver") continue;
      if (!except.empty() && e.path().filename().string().rfind(except + ".", 0) == 0) continue;
      struct stat sb{}; if (::stat(e.path().string().c_str(), &sb) == 0 && sb.st_nlink > 1 && !seen.insert({sb.st_dev, sb.st_ino}).second) continue;
      t += e.file_size();
    }
    data_ensure(); { std::lock_guard<std::mutex> lk(dmu_); t += data_bytes_; }   // chunks of the corpus (data shards): the running sum, not a scan of the directory
    return t;
  }
  // ---- the corpus: data shards (src/data.hpp) --------------------------------------------------------------------------------------------------------------------
  std::string data_file(const std::string& name) const { return o_.dir + "/data/" + name + ".dat"; }   // (callers check data::valid_name first: the name becomes a file name)
  // The inventory of the corpus chunks on this disk, kept in memory and changed one chunk at a time (store_data, DDROP): the heartbeat used to scan the directory and send the whole list every second - for a node with a
  // terabyte of 4 MB chunks (250,000 of them) that is 250,000 file checks and 7 MB a second. Now it carries one number (data::inv_hash summed), and the list only when the leader asks for it. The directory is
  // read again every SYNCZERO_DATA_RESCAN_S seconds (600) to notice what changed behind this program's back (a file deleted by hand, a disk that lost a chunk).
  std::mutex dmu_; std::map<std::string, size_t> data_inv_; uint64_t data_hash_ = 0; size_t data_bytes_ = 0; double data_scan_t_ = 0; std::atomic<bool> send_full_{true};
  void data_scan_locked() {
    data_inv_.clear(); data_hash_ = 0; data_bytes_ = 0; std::error_code ec;
    for (auto& e : fs::directory_iterator(o_.dir + "/data", ec)) if (e.is_regular_file(ec) && e.path().extension() == ".dat") { const std::string nm = e.path().stem().string(); const size_t sz = (size_t)e.file_size(ec); data_inv_[nm] = sz; data_hash_ += data::inv_hash(nm, sz); data_bytes_ += sz; }
    data_scan_t_ = now_s();
  }
  void data_ensure() { std::lock_guard<std::mutex> lk(dmu_); const char* e = getenv("SYNCZERO_DATA_RESCAN_S"); const double every = e ? std::max(1.0, atof(e)) : 600.0; if (data_scan_t_ == 0 || now_s() - data_scan_t_ > every) { const uint64_t before = data_hash_; data_scan_locked(); if (before != data_hash_) send_full_ = true; } }
  void data_added(const std::string& nm, size_t sz) { std::lock_guard<std::mutex> lk(dmu_); if (data_scan_t_ == 0) return; auto it = data_inv_.find(nm); if (it != data_inv_.end()) { data_hash_ -= data::inv_hash(nm, it->second); data_bytes_ -= it->second; it->second = sz; } else data_inv_[nm] = sz; data_hash_ += data::inv_hash(nm, sz); data_bytes_ += sz; }
  void data_removed(const std::string& nm) { std::lock_guard<std::mutex> lk(dmu_); auto it = data_inv_.find(nm); if (it == data_inv_.end()) return; data_hash_ -= data::inv_hash(nm, it->second); data_bytes_ -= it->second; data_inv_.erase(it); }
  std::map<std::string, size_t> present_data() {
    data_ensure(); std::lock_guard<std::mutex> lk(dmu_); return data_inv_;
  }
  bool read_data(const std::string& name, size_t off, size_t len, std::string& out) {   // a range of a chunk; false if this node has no such bytes
    if (!data::valid_name(name) || len == 0 || len > (64u << 20)) return false;
    std::ifstream f(data_file(name), std::ios::binary); if (!f) return false;
    f.seekg(0, std::ios::end); const size_t size = (size_t)f.tellg(); if (off > size || len > size - off) return false;
    out.resize(len); f.seekg((std::streamoff)off); f.read(&out[0], (std::streamsize)len); return (bool)f;
  }
  std::string store_data(const std::string& name, const std::string& hash, const std::string& bytes) {   // a chunk, whole and checked against its content hash
    if (!data::valid_name(name)) return "bad data name";
    if (bytes.empty() || bytes.size() > (64u << 20)) return "bad chunk size";
    if (data::content_hash(bytes) != hash) return "data hash mismatch (the chunk was damaged on the way)";
    std::lock_guard<std::mutex> lk(mu_); std::error_code ec; const size_t had = fs::exists(data_file(name), ec) ? (size_t)fs::file_size(data_file(name), ec) : 0;
    if (o_.disk_quota && used() - had + bytes.size() > o_.disk_quota) return "quota exceeded";
    const std::string werr = write_atomic(data_file(name), bytes); if (werr.empty()) data_added(name, bytes.size()); return werr;
  }
  // The windows of a chained step, as the trainer described them (one line per sequence, src/data.hpp): fetched from the nodes that hold the data shards - this node's
  // own disk first - and turned into what the first hop takes: int32 tokens, then int32 targets.
  std::string windows_input(int S, int T, const std::string& desc, std::string& in) {
    // A first line "@tok <hash>" says the model has a tokenizer: the windows then describe SPANS of bytes (bpe::span_bytes) and what the first hop takes are the tokens found in them (bpe::window_tokens).
    std::vector<std::string> lines; std::string tokhash; { std::istringstream ls(desc); std::string l; while (std::getline(ls, l)) { if (l.empty()) continue; if (l.rfind("@tok ", 0) == 0) tokhash = l.substr(5); else lines.push_back(l); } }
    std::shared_ptr<const bpe::Tokenizer> tk;
    if (!tokhash.empty()) { std::lock_guard<std::mutex> lk(lmu_); if (!tok_ || tok_hash_ != tokhash) return "this node does not have the tokenizer the trainer uses (" + tokhash + "; it has " + tok_hash_ + ")"; tk = tok_; }
    if ((int)lines.size() != S) return "the data description has " + std::to_string(lines.size()) + " windows, expected " + std::to_string(S);
    std::vector<std::string> win(S), errs(S); std::vector<std::thread> th; std::vector<char> ok(S, 0);
    const data::LocalRead local = [this](const std::string& sh, size_t off, size_t len, std::string& out) { return read_data(sh, off, len, out); };
    for (int b = 0; b < S; b++) th.emplace_back([&, b] { ok[b] = data::fetch_window(lines[b], local, win[b], errs[b]); });
    for (auto& t : th) t.join();
    const size_t rows = (size_t)S * T; in.assign(rows * 8, '\0');
    for (int b = 0; b < S; b++) {
      if (!ok[b]) return errs[b];
      if (tk) {
        std::vector<int> w; bpe::window_tokens(*tk, win[b], true, (size_t)T + 1, w);
        for (int t = 0; t < T; t++) { const int32_t x = w[t], y = w[t + 1]; memcpy(&in[((size_t)b * T + t) * 4], &x, 4); memcpy(&in[rows * 4 + ((size_t)b * T + t) * 4], &y, 4); }
        continue;
      }
      if (win[b].size() != (size_t)T + 1) return "a data window has " + std::to_string(win[b].size()) + " bytes, expected " + std::to_string(T + 1);
      for (int t = 0; t < T; t++) { const int32_t x = (unsigned char)win[b][t], y = (unsigned char)win[b][t + 1]; memcpy(&in[((size_t)b * T + t) * 4], &x, 4); memcpy(&in[rows * 4 + ((size_t)b * T + t) * 4], &y, 4); }
    }
    return "";
  }
  // On Windows a file that is memory-mapped (the shard cache serves from mapped files) cannot be replaced: the mappings of the shard are let go of first (the cache maps it again when it is next used). On Linux
  // the old file simply lives on until it is unmapped.
  void release_mappings_for(const std::string& p) {
#ifdef _WIN32
    const fs::path fp(p); const std::string name = fp.filename().string(); const size_t dot = name.find('.');
    if (dot == std::string::npos || fp.parent_path().filename() != "shards") return;
    cache_.invalidate_family(name.substr(0, dot));
#else
    (void)p;
#endif
  }
  void remove_file(const std::string& p) { std::error_code ec; for (int i = 0; i < 100; i++) { release_mappings_for(p); fs::remove(p, ec); if (!ec) return; std::this_thread::sleep_for(std::chrono::milliseconds(5)); } }   // (on Linux the first attempt always works)
  void replace_file(const std::string& from, const std::string& to) { std::error_code ec; os::rename_with(from, to, ec, [&] { release_mappings_for(to); }); if (ec) throw fs::filesystem_error("rename", from, to, ec); }
  std::string write_atomic(const std::string& p, const std::string& data) {
    const auto wt0 = std::chrono::steady_clock::now();
    { std::ofstream f(p + ".tmp", std::ios::binary); f.write(data.data(), data.size()); if (!f) return "disk write failed"; }
    sync_drop(p + ".tmp"); replace_file(p + ".tmp", p); os::flush_later(p);
#ifdef _WIN32
    { const long ms = (long)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - wt0).count(); if (ms > 300) fprintf(stderr, "[worker] slow write_atomic: %ld ms, %zu bytes, %s\n", ms, data.size(), p.c_str()); }
#endif
    if (p.rfind(o_.dir, 0) == 0) note_written(data.size());   // the RAM directory is not on disk
    return "";
  }
  std::string write_parts(const std::string& p, std::initializer_list<std::pair<const void*, size_t>> parts) {   // write_atomic for data that is not in one string (no copy is made to join it)
    size_t total = 0; { std::ofstream f(p + ".tmp", std::ios::binary); for (auto& [d, n] : parts) { f.write((const char*)d, (std::streamsize)n); total += n; } if (!f) return "disk write failed"; }
    sync_drop(p + ".tmp"); replace_file(p + ".tmp", p); os::flush_later(p);
    if (p.rfind(o_.dir, 0) == 0) note_written(total);   // the RAM directory is not on disk
    return "";
  }
  void write_ver(const std::string& s, long v) { { std::ofstream f(path(s, ".ver.tmp")); f << v << "\n"; } os::rename(path(s, ".ver.tmp"), path(s, ".ver")); }

  // ---- sessions / KV cache (counted against the RAM quota) ----
  std::shared_ptr<Sess> get_session(uint64_t sid, const Config& cf) {
    std::lock_guard<std::mutex> lk(smu_); auto& sp = sess_[sid];
    if (!sp) { sp = std::make_shared<Sess>(); sp->layers.resize(cf.layers); }
    sp->last = now_s(); return sp;
  }
  // Reserve `need` bytes of KV space for session s (caller holds smu_). KV is limited to a share of the RAM
  // quota and the weight cache gives back what KV takes. "busy:" = other sessions are mid-step right now.
  std::string try_reserve_kv_locked(const Sess& s, size_t need) {
    if (!o_.ram_quota) { kv_bytes_ += need; return ""; }
    while (kv_bytes_ + need > kv_max_) {   // KV share is full: drop the least recently used IDLE session (it is re-prefilled on demand)
      auto victim = sess_.end();
      for (auto it = sess_.begin(); it != sess_.end(); ++it) if (it->second.use_count() == 1 && it->second.get() != &s && (victim == sess_.end() || it->second->last < victim->second->last)) victim = it;
      if (victim == sess_.end()) return "busy: KV cache budget exhausted (other sessions are mid-step)";
      kv_bytes_ -= victim->second->bytes; sess_.erase(victim);
    }
    kv_bytes_ += need;
    if (!cache_.shrink_to_fit()) { kv_bytes_ -= need; return "busy: cannot shrink the weight cache (resident shards are in use)"; }
    return "";
  }
  std::string ensure_kv(Sess& s, int l, const Config& cf) {
    if (!s.layers[l].k.empty()) return "";
    size_t need = 2ull * cf.ctx * cf.kvd() * sizeof(float); std::string err;
    for (int attempt = 0; attempt < 200; attempt++) {   // space is only short while OTHER sessions are mid-step: wait up to ~1 s (backpressure) before failing
      { std::lock_guard<std::mutex> lk(smu_); err = try_reserve_kv_locked(s, need); if (err.empty()) { s.bytes += need; break; } }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (!err.empty()) return err;
    s.layers[l].k.resize((size_t)cf.ctx * cf.kvd()); s.layers[l].v.resize((size_t)cf.ctx * cf.kvd()); return "";
  }
  void end_session(uint64_t sid) {
    std::lock_guard<std::mutex> lk(smu_); auto it = sess_.find(sid);
    if (it != sess_.end() && it->second.use_count() == 1) { kv_bytes_ -= it->second->bytes; sess_.erase(it); }
  }
  void expire_sessions(double ttl) {
    std::lock_guard<std::mutex> lk(smu_); double t = now_s();
    for (auto it = sess_.begin(); it != sess_.end();) {
      if (it->second.use_count() == 1 && t - it->second->last > ttl) { kv_bytes_ -= it->second->bytes; it = sess_.erase(it); } else ++it;
    }
  }

  // FAN-OUT serving (RUNY): the experts' outputs of group shards for R rows of a block's open record. No session, no cache of its own: only the weights of the shards at this epoch. The reply is the groups'
  // outputs back to back (each group: its experts in ascending order, each expert the rows that chose it), which whoever holds the record adds in expert order (moe_fanout_combine).
  std::string run_ys(const Config& cf, const std::string& list, int R, const std::string& in, std::string& out, long epoch) {
    auto acq = [epoch](const std::string& nm) { return epoch >= 0 ? nm + "@" + std::to_string(epoch) : nm; };
    if (R < 1 || !cf.moe() || cf.egroup < 1) return "bad request"; if (in.size() != (size_t)R * moe_fw(cf) * 4) return "bad record payload";
    std::vector<std::string> names; { std::istringstream ls(list); std::string t; while (std::getline(ls, t, ',')) if (!t.empty()) names.push_back(t); }
    if (names.empty()) return "no shards";
    std::vector<float> rec((size_t)R * moe_fw(cf)); memcpy(rec.data(), in.data(), in.size()); const int ring = cf.layers + 2; std::string err;
    for (size_t i = 0; i < names.size(); i++) {
      if (!shard_is_group(names[i])) return "RUNY takes group shards only: " + names[i];
      if (i + 1 < names.size()) cache_.prefetch(acq(names[i + 1]), ring);
      auto ls = cache_.acquire(acq(names[i]), ring, err); if (!ls) return acquire_err(err, names[i], epoch);
      { const std::string se = shape_err(*ls.ws, cf, names[i]); if (!se.empty()) return se; }
      int gl = 0, gi = 0; shard_group(names[i], gl, gi); if (gl >= cf.layers) return "layer out of range";
      std::vector<float> ys; moe_group_ys(cf, group_ws(cf, *ls.ws, gl, gi), gi * cf.egroup, std::min(cf.experts, (gi + 1) * cf.egroup), rec.data(), R, ys);
      out.append((const char*)ys.data(), ys.size() * 4);
    }
    return "";
  }
  std::string run(const Config& cf, uint64_t sid, int pos, int n, const std::string& list, const std::string& in, std::string& out, long epoch = -1) {
    auto acq = [epoch](const std::string& nm) { return epoch >= 0 ? nm + "@" + std::to_string(epoch) : nm; };   // the cache key of a shard at this epoch
    if (n < 1 || pos < 0 || pos + n > cf.ctx) return "bad position range";
    std::vector<std::string> names; { std::istringstream ls(list); std::string t; while (std::getline(ls, t, ',')) if (!t.empty()) names.push_back(t); }
    if (names.empty()) return "no shards";
    const int d = cf.d, ring = cf.layers + 2;
    std::shared_ptr<Sess> sp; std::unique_lock<std::mutex> sl;
    if (sid) { sp = get_session(sid, cf); sl = std::unique_lock<std::mutex>(sp->m);
      if (sp->epoch != epoch) { if (pos > 0) return "nocache: the session was started on another epoch"; sp->epoch = epoch; } }   // KV caches only mean something for the model they were computed with
    KVLayer tmpkv;   // sid == 0: stateless call, throwaway cache
    const bool first_group = shard_is_group(names[0]); const size_t Wf = first_group ? (size_t)moe_fw(cf) : (size_t)d;   // (a block whose experts are in group shards travels as an open record, src/model.hpp)
    std::vector<float> x((size_t)n * d), rec; bool open = false; size_t i = 0; std::string err;
    if (names.size() > 1) cache_.prefetch(acq(names[1]), ring);
    if (names[0] == "emb") {
      if (in.size() != (size_t)n * 4) return "bad token payload";
      std::vector<int32_t> tok(n); memcpy(tok.data(), in.data(), in.size());
      for (int t : tok) if (t < 0 || t >= cf.vocab) return "token out of range";
      auto ls = cache_.acquire(acq("emb"), ring, err); if (!ls) return acquire_err(err, "emb", epoch);
      embed_forward(cf, ls.ws->data("tok_emb"), cf.llama() ? nullptr : ls.ws->data("pos_emb"), tok.data(), n, x.data(), pos); i = 1;
    } else {
      if (in.size() != (size_t)n * Wf * 4) return "bad activation payload";
      if (first_group) { rec.resize((size_t)n * Wf); memcpy(rec.data(), in.data(), in.size()); open = true; } else memcpy(x.data(), in.data(), in.size());
    }
    for (; i < names.size(); i++) {
      const std::string& nm = names[i];
      if (i + 1 < names.size()) cache_.prefetch(acq(names[i + 1]), ring);   // overlap the next shard's disk read with this one's compute
      auto ls = cache_.acquire(acq(nm), ring, err); if (!ls) return acquire_err(err, nm, epoch);
      { const std::string se = shape_err(*ls.ws, cf, nm); if (!se.empty()) return se; }
      auto& ws = *ls.ws;
      if (nm == "head") {
        if (i + 1 != names.size()) return "head must be the last shard"; if (open) return "the head needs the closed stream";
        std::vector<float> lg(cf.vocab); head_last(cf, ws.data("final_norm"), ws.has("lm_head") ? ws.data("lm_head") : nullptr, &x[(size_t)(n - 1) * d], lg.data(), q8_of(ws, "lm_head"));
        out.assign((const char*)lg.data(), lg.size() * 4); return "";
      }
      if (nm.size() < 2 || nm[0] != 'l' || !isdigit((unsigned char)nm[1])) return "bad shard name " + nm;
      int l = atoi(nm.c_str() + 1); if (l >= cf.layers) return "layer out of range";
      KVLayer* kv = sp ? &sp->layers[l] : &tmpkv;
      if (pos > kv->len) return "nocache " + std::to_string(kv->len);
      if (sp) { err = ensure_kv(*sp, l, cf); if (!err.empty()) return err; }
      if (shard_is_group(nm)) {
        int gl = 0, gi = 0; shard_group(nm, gl, gi); if (!open) return "a group shard needs the record of its block"; MoeAct ma; std::vector<float> xn2b; const bool last = gi + 1 >= cf.groups();
        moe_group_forward(cf, group_ws(cf, ws, gl, gi), gi * cf.egroup, std::min(cf.experts, (gi + 1) * cf.egroup), rec.data(), n, ma, xn2b, last, x.data()); if (last) open = false; continue;
      }
      if (open) return "a block cannot start inside another";
      const bool front = block_is_front(cf, nm); LayerW w = layer_ws(cf, ws, l, front);
      if (front) { rec.assign((size_t)n * moe_fw(cf), 0.f); layer_forward_kv(cf, w, x.data(), n, pos, *kv, rec.data()); open = true; }
      else layer_forward_kv(cf, w, x.data(), n, pos, *kv);
    }
    if (open) { out.assign((const char*)rec.data(), rec.size() * 4); return ""; }
    out.assign((const char*)x.data(), x.size() * 4); return "";
  }


  // RUNB: one pipeline hop for SEVERAL sessions at once (continuous batching). payload = B x {u64 sid, i32 pos,
  // i32 n}, then the rows of all sequences back to back (int32 tokens if the first shard is "emb", else float
  // activations). Reply = logits [B, vocab] (last position of each sequence) if the chain ends with "head",
  // else the rows [sum n, d]. Each layer's weights are acquired ONCE for the whole batch.
  std::string run_batch(const Config& cf, const std::string& list, int B, const std::string& in, std::string& out, long epoch = -1) {
    auto acq = [epoch](const std::string& nm) { return epoch >= 0 ? nm + "@" + std::to_string(epoch) : nm; };
    struct Q { uint64_t sid; int32_t pos, n; };
    static_assert(sizeof(Q) == 16, "batch table entry must be 16 bytes");
    const size_t tab = (size_t)B * sizeof(Q);
    if (B < 1 || in.size() < tab) return "bad batch payload";
    std::vector<Q> q(B); memcpy(q.data(), in.data(), tab);
    std::vector<int> row0(B + 1, 0);
    for (int i = 0; i < B; i++) {
      if (q[i].sid == 0 || q[i].n < 1 || q[i].pos < 0 || q[i].pos + q[i].n > cf.ctx) return "bad position range";
      for (int j = 0; j < i; j++) if (q[j].sid == q[i].sid) return "duplicate session in batch";
      row0[i + 1] = row0[i] + q[i].n;
    }
    const int total = row0[B], d = cf.d, ring = cf.layers + 2;
    std::vector<std::string> names; { std::istringstream ls(list); std::string t; while (std::getline(ls, t, ',')) if (!t.empty()) names.push_back(t); }
    if (names.empty()) return "no shards";
    std::vector<std::shared_ptr<Sess>> ss(B); for (int i = 0; i < B; i++) ss[i] = get_session(q[i].sid, cf);
    std::vector<int> ord(B); std::iota(ord.begin(), ord.end(), 0); std::sort(ord.begin(), ord.end(), [&](int a, int b) { return q[a].sid < q[b].sid; });
    std::vector<std::unique_lock<std::mutex>> locks; for (int i : ord) locks.emplace_back(ss[i]->m);   // sid order: no deadlock between overlapping batches
    for (int i = 0; i < B; i++) if (ss[i]->epoch != epoch) { if (q[i].pos > 0) return "nocache: a session was started on another epoch"; ss[i]->epoch = epoch; }
    const bool first_group = shard_is_group(names[0]); const size_t Wf = first_group ? (size_t)moe_fw(cf) : (size_t)d;   // (an open record when the first shard is a group of experts)
    std::vector<float> x((size_t)total * d), rec; bool open = false; std::string err; size_t i = 0;
    const char* rows = in.data() + tab; const size_t rowbytes = in.size() - tab;
    if (names.size() > 1) cache_.prefetch(acq(names[1]), ring);
    if (names[0] == "emb") {
      if (rowbytes != (size_t)total * 4) return "bad token payload";
      std::vector<int32_t> tok(total); memcpy(tok.data(), rows, rowbytes);
      for (int t : tok) if (t < 0 || t >= cf.vocab) return "token out of range";
      auto ls = cache_.acquire(acq("emb"), ring, err); if (!ls) return acquire_err(err, "emb", epoch);
      for (int k = 0; k < B; k++) embed_forward(cf, ls.ws->data("tok_emb"), cf.llama() ? nullptr : ls.ws->data("pos_emb"), &tok[row0[k]], q[k].n, &x[(size_t)row0[k] * d], q[k].pos);
      i = 1;
    } else {
      if (rowbytes != (size_t)total * Wf * 4) return "bad activation payload";
      if (first_group) { rec.resize((size_t)total * Wf); memcpy(rec.data(), rows, rowbytes); open = true; } else memcpy(x.data(), rows, rowbytes);
    }
    for (; i < names.size(); i++) {
      const std::string& nm = names[i];
      if (i + 1 < names.size()) cache_.prefetch(acq(names[i + 1]), ring);
      auto ls = cache_.acquire(acq(nm), ring, err); if (!ls) return acquire_err(err, nm, epoch);
      { const std::string se = shape_err(*ls.ws, cf, nm); if (!se.empty()) return se; }
      auto& ws = *ls.ws;
      if (nm == "head") {
        if (i + 1 != names.size()) return "head must be the last shard"; if (open) return "the head needs the closed stream";
        std::vector<float> last((size_t)B * d), lg((size_t)B * cf.vocab);
        for (int k = 0; k < B; k++) memcpy(&last[(size_t)k * d], &x[(size_t)(row0[k + 1] - 1) * d], d * sizeof(float));
        head_rows(cf, ws.data("final_norm"), ws.has("lm_head") ? ws.data("lm_head") : nullptr, last.data(), B, lg.data(), q8_of(ws, "lm_head"));
        out.assign((const char*)lg.data(), lg.size() * 4); return "";
      }
      if (nm.size() < 2 || nm[0] != 'l' || !isdigit((unsigned char)nm[1])) return "bad shard name " + nm;
      int l = atoi(nm.c_str() + 1); if (l >= cf.layers) return "layer out of range";
      if (shard_is_group(nm)) {
        int gl = 0, gi = 0; shard_group(nm, gl, gi); if (!open) return "a group shard needs the record of its block"; MoeAct ma; std::vector<float> xn2b; const bool last = gi + 1 >= cf.groups();
        moe_group_forward(cf, group_ws(cf, ws, gl, gi), gi * cf.egroup, std::min(cf.experts, (gi + 1) * cf.egroup), rec.data(), total, ma, xn2b, last, x.data()); if (last) open = false; continue;
      }
      if (open) return "a block cannot start inside another";
      std::vector<SeqRef> refs(B);
      for (int k = 0; k < B; k++) {
        KVLayer* kv = &ss[k]->layers[l];
        if (q[k].pos > kv->len) return "nocache " + std::to_string(k);
        err = ensure_kv(*ss[k], l, cf); if (!err.empty()) return err;
        refs[k] = SeqRef{q[k].n, q[k].pos, kv};
      }
      const bool front = block_is_front(cf, nm); LayerW w = layer_ws(cf, ws, l, front);
      if (front) { rec.assign((size_t)total * moe_fw(cf), 0.f); layer_forward_kv_multi(cf, w, x.data(), refs, rec.data()); open = true; }
      else layer_forward_kv_multi(cf, w, x.data(), refs);
    }
    if (open) { out.assign((const char*)rec.data(), rec.size() * 4); return ""; }
    out.assign((const char*)x.data(), x.size() * 4); return "";
  }

  void hello() {
    std::string pl; size_t u; size_t kvb;
    { std::lock_guard<std::mutex> lk(mu_);
      for (auto& sn : present_shards()) { long v = disk_version(sn); if (v >= 0) pl += sn + " " + std::to_string(v) + "\n"; }   // serving truth: the disk copies (the RAM training state is for the trainer: TVER)
      for (auto& [sn, st, v] : snap_list()) pl += sn + "@" + std::to_string(v) + " " + std::to_string(v) + "\n";   // published epochs: "shard@version"
      for (auto& sn : present_shards()) for (long v : q8_versions(sn)) { const long e = q8::epoch_of(v); pl += sn + "@" + std::to_string(e) + " " + std::to_string(e) + "\n"; }   // the int8 copies: "shard@(version | kEpochBit)"
      { data_ensure(); std::lock_guard<std::mutex> dl(dmu_);   // the corpus: always one number (and how many chunks), the whole list only if the leader asked for it ("data/name size" per chunk, after a "datafull" line)
        pl += "datainv " + std::to_string((unsigned long long)(data_hash_ & data::kInvMask)) + "\ndatacount " + std::to_string(data_inv_.size()) + "\n";
        if (send_full_.exchange(false)) { pl += "datafull 1\n"; for (auto& [dn, sz] : data_inv_) pl += "data/" + dn + " " + std::to_string(sz) + "\n"; } }
      { std::lock_guard<std::mutex> rl(rttmu_); for (auto& [peer, us] : rtt_us_) pl += "rtt/" + peer + " " + std::to_string((long)us) + "\n"; }
      u = used(); }
    kvb = kv_bytes_.load();
    auto st = cache_.stats();
    std::ostringstream l;
    l << "HELLO " << o_.name << ' ' << host_now() << ' ' << o_.port << ' ' << o_.disk_quota << ' ' << u << ' ' << o_.ram_quota << ' ' << (cache_.resident_bytes() + ram_train_.load()) << ' ' << kvb << ' '
      << st.hits << ' ' << st.misses << ' ' << st.prefetch_loads << ' ' << st.evictions << ' ' << st.read_bytes << ' ' << (long)(st.stall_s * 1000) << ' ' << o_.threads << ' ' << rss_bytes() << ' ' << weight_cap_for(kvb);
    std::error_code sec; const auto sp = fs::space(o_.dir, sec); struct stat sd{}; stat(o_.dir.c_str(), &sd); const double la0 = os::load_average();   // the machine this node runs on
    l << ' ' << std::thread::hardware_concurrency() << ' ' << (long)(la0 * 100) << ' ' << (size_t)(sec ? 0 : sp.available) << ' ' << (size_t)(sec ? 0 : sp.capacity) << ' ' << (unsigned long)sd.st_dev;
    std::string lh; int lp;
    { std::lock_guard<std::mutex> lk(lmu_); lh = leader_host_; lp = leader_port_; l << ' ' << leader_term_ << ' ' << seq_ << ' ' << (o_.eligible ? 1 : 0); }
    l << ' ' << written_24h() << ' ' << write_budget_ << ' ' << api_bound_ << ' ' << crypto::hex(node_key_.pk, 32) << ' ' << (long)(bench_ * 10) << ' ' << trainer_state_.load() << ' ' << (o_.always_on ? 1 : 0) << ' ' << numerics_class() << ' ' << update::running_version() << ' ' << (upd_rejected_.load() ? 2 : prob_active_.load() ? 3 : upd_staged_.load() ? 1 : 0) << ' ' << loc_get() << ' ' << formats::kProto();   // (the last word: the protocol this program speaks)   // (the arithmetic this build does: the swarm is one class, see numerics.hpp)   // (the port of this node's dashboard: the master lists it)
    auto r = net::rpc(lh, lp, l.str(), &pl, 500, 2000);
    if (r.ok) { on_leader_reply(r); sync_tokenizer(); }
    static double last_warn = 0; double t = now_s();
    if (!r.ok && (r.line.rfind("ERR name", 0) == 0 || r.line.rfind("ERR identity", 0) == 0 || r.line.rfind("ERR numerics", 0) == 0 || r.line.rfind("ERR proto", 0) == 0) && t - last_warn > 30) { fprintf(stderr, "[worker %s] master refused: %s\n", net::disp(o_.name).c_str(), r.line.c_str()); last_warn = t; }
  }

  // Install a received shard: a plain weights image (push) or a bundle with optimizer state (replication, repair, training).
  std::string store(const std::string& s, long ver, const std::string& data) {
    std::lock_guard<std::mutex> lk(mu_);
    { long cur = version(s); if (cur >= 0 && ver <= cur) return ""; }   // never go back in time: a late/duplicate copy of an older version must not overwrite a newer one (repair vs. training)
    if (ram_active_) ram_adopt(s);   // during a RAM-mode training run a healed replica joins it
    std::string w, o; bool bundled = split_bundle(data, w, o);
    if (o_.disk_quota && used(s) + data.size() > o_.disk_quota) return "quota exceeded";
    std::string err = write_atomic(path(s, ".bin"), w); if (!err.empty()) return err;
    if (bundled && !o.empty()) { err = write_atomic(path(s, ".opt"), o); if (!err.empty()) return err; }
    else remove_file(path(s, ".opt"));   // new weights without optimizer state (push): the old moments no longer apply
    write_ver(s, ver); invalidate_state(s); return "";
  }
  std::string init(const std::string& s, uint64_t seed, const Config& cf, long ver = 0, bool zero = false, long ostep = -1) {
    std::lock_guard<std::mutex> lk(mu_);
    auto specs = shard_specs(cf, s); if (specs.empty()) return "unknown shard";
    if (o_.disk_quota && used(s) + shard_bytes(cf, s) > o_.disk_quota) return "quota exceeded";
    std::string tmp = path(s, ".bin.tmp"); WeightStore::create(tmp, specs);
    { WeightStore ws; ws.open(tmp);
      for (auto& sp : specs) {
        init_tensor(cf, sp.name, ws.data(sp.name), spec_numel(sp), seed);
        if (zero && (sp.name.ends_with(".wo") || sp.name.ends_with(".w2"))) std::fill(ws.data(sp.name), ws.data(sp.name) + spec_numel(sp), 0.f);   // a grown block: adds nothing until it learns
      } }
    sync_drop(tmp); note_written(shard_bytes(cf, s));
    if (ostep >= 0) { const size_t nf = shard_numel(cf, s); std::string err = write_atomic(path(s, ".opt"), make_opt(ostep, std::vector<float>(nf, 0.f), std::vector<float>(nf, 0.f))); if (!err.empty()) return err; }   // zero moments at the swarm's optimizer step
    os::rename(tmp, path(s, ".bin")); write_ver(s, ver); invalidate_state(s); return "";
  }

  // ---- growing the model while the swarm runs (Master::grow) --------------------------------------------------------------------------------
  // Phase 1 (GROWSTAGE): this copy of an existing shard is prepared for the grown model next to the live one: files *.grow. A block shard gets its MLP
  // widened (weights and Adam moments), emb / head stay as they are; the new version is recorded. Phase 2 (GROWCOMMIT) swaps the files in and bumps the
  // version. Until then nothing has changed, so a failure in phase 1 is cleaned up with GROWABORT. Replicas that were not touched fall one version behind
  // and are repaired by the ordinary FETCH. Callers hold tmu_ and mu_.
  // The experts of a block move into GROUP SHARDS (Master::grow, expert_group): this node holds the block's shard, so it stages the block's front-only shard AND its new group shards, side by side, from the same
  // numbers (weights and Adam moments). Nothing is visible before GROWCOMMIT, which the leader sends for every one of these shards to this node.
  std::string grow_stage_convert(const std::string& shard, long newver, const Config& oc, const Config& nc, long& ostep) {
    ostep = -1; std::string o = fs::exists(path(shard, ".opt")) ? read_nocache(path(shard, ".opt")) : ""; if (o.size() >= 24) { uint64_t tt; memcpy(&tt, o.data() + 8, 8); ostep = (long)tt; }
    const int l = atoi(shard.c_str() + 1); std::vector<std::string> targets{shard}; for (int g = 0; g < nc.groups(); g++) targets.push_back("l" + std::to_string(l) + "g" + std::to_string(g));
    const auto specs = shard_specs(oc, shard); WeightStore ws; try { ws.load(path(shard, ".bin")); } catch (std::exception& e) { return e.what(); }
    TensorMap w, mm, vv; for (auto& sp : specs) { if (ws.numel(sp.name) != spec_numel(sp)) return "shard " + shard + " does not have the old shape (already converted?)"; w[sp.name].assign(ws.data(sp.name), ws.data(sp.name) + spec_numel(sp)); }
    long t0 = 0; if (!o.empty()) { std::vector<float> m, v; if (!parse_opt(o, shard_numel(oc, shard), t0, m, v)) return "corrupt optimizer state"; size_t off = 0; for (auto& sp : specs) { const size_t n = spec_numel(sp); mm[sp.name].assign(m.begin() + off, m.begin() + off + n); vv[sp.name].assign(v.begin() + off, v.begin() + off + n); off += n; } }
    size_t need = 0; for (auto& t : targets) need += shard_bytes(nc, t) * (o.empty() ? 1 : 3); if (o_.disk_quota && used() + need > o_.disk_quota) return "quota exceeded (the converted shards are staged next to the old one)";
    for (auto& t : targets) {
      const auto nspecs = shard_specs(nc, t); TensorMap gw = convert_shard_tensors(nc, t, w); std::string err;
      if (!(err = write_atomic(path(t, ".bin.grow"), WeightStore::build(nspecs, [&](const std::string& n) { return gw.at(n).data(); }))).empty()) return err;
      if (!o.empty()) { TensorMap gm = convert_shard_tensors(nc, t, mm), gv = convert_shard_tensors(nc, t, vv); std::vector<float> m2, v2; for (auto& sp : nspecs) { m2.insert(m2.end(), gm.at(sp.name).begin(), gm.at(sp.name).end()); v2.insert(v2.end(), gv.at(sp.name).begin(), gv.at(sp.name).end()); }
        if (!(err = write_atomic(path(t, ".opt.grow"), make_opt(t0, m2, v2))).empty()) return err; }
      { std::ofstream f(path(t, ".stg.grow")); f << newver << " 1\n"; }
    }
    return "";
  }
  std::string grow_stage(const std::string& shard, long newver, uint64_t seed, const Config& oc, const Config& nc, long& ostep) {
    if (ram_active_) return "the training state is in RAM: finish the training run first";
    if (version(shard) != newver - 1) return "shard " + shard + " is at version " + std::to_string(version(shard)) + ", expected " + std::to_string(newver - 1);
    if (nc.egroup > 0 && oc.egroup == 0 && oc.moe() && shard.size() > 1 && shard[0] == 'l' && isdigit((unsigned char)shard[1])) return grow_stage_convert(shard, newver, oc, nc, ostep);
    const bool block = shard.size() > 1 && shard[0] == 'l' && isdigit((unsigned char)shard[1]), resize = nc.d != oc.d || (block && (nc.ff != oc.ff || nc.moe() != oc.moe() || nc.experts != oc.experts));
    ostep = -1; std::string o = fs::exists(path(shard, ".opt")) ? read_nocache(path(shard, ".opt")) : "";
    if (o.size() >= 24) { uint64_t tt; memcpy(&tt, o.data() + 8, 8); ostep = (long)tt; }
    std::string err;
    if (resize) {
      const auto specs = shard_specs(oc, shard), nspecs = shard_specs(nc, shard); WeightStore ws; try { ws.load(path(shard, ".bin")); } catch (std::exception& e) { return e.what(); }
      TensorMap w; for (auto& sp : specs) { if (ws.numel(sp.name) != spec_numel(sp)) return "shard " + shard + " does not have the old shape (already grown?)"; w[sp.name].assign(ws.data(sp.name), ws.data(sp.name) + spec_numel(sp)); }
      TensorMap gw = grow_shard_tensors(oc, nc, shard, w, true, seed);
      const std::string img = WeightStore::build(nspecs, [&](const std::string& n) { return gw.at(n).data(); });
      std::string oimg;
      if (!o.empty()) {
        long t0 = 0; std::vector<float> m, v; if (!parse_opt(o, shard_numel(oc, shard), t0, m, v)) return "corrupt optimizer state";
        TensorMap mm, vv; size_t off = 0; for (auto& sp : specs) { const size_t n = spec_numel(sp); mm[sp.name].assign(m.begin() + off, m.begin() + off + n); vv[sp.name].assign(v.begin() + off, v.begin() + off + n); off += n; }
        TensorMap gm = grow_shard_tensors(oc, nc, shard, mm, false, seed), gv = grow_shard_tensors(oc, nc, shard, vv, false, seed); std::vector<float> m2, v2;
        for (auto& sp : nspecs) { m2.insert(m2.end(), gm.at(sp.name).begin(), gm.at(sp.name).end()); v2.insert(v2.end(), gv.at(sp.name).begin(), gv.at(sp.name).end()); }
        oimg = make_opt(t0, m2, v2);
      }
      if (o_.disk_quota && used() + img.size() + oimg.size() > o_.disk_quota) return "quota exceeded (the grown shard is staged next to the old one)";
      if (!(err = write_atomic(path(shard, ".bin.grow"), img)).empty()) return err;
      if (!oimg.empty() && !(err = write_atomic(path(shard, ".opt.grow"), oimg)).empty()) return err;
    }
    { std::ofstream f(path(shard, ".stg.grow")); f << newver << " " << (resize ? 1 : 0) << "\n"; }
    return "";
  }
  std::string grow_commit(const std::string& shard, long newver) {   // idempotent
    if (version(shard) == newver) return "";
    std::ifstream f(path(shard, ".stg.grow")); long nv = 0; int resize = 0;
    if (!(f >> nv >> resize) || nv != newver) return "nothing is staged for version " + std::to_string(newver);
    f.close();
    if (resize) { replace_file(path(shard, ".bin.grow"), path(shard, ".bin")); if (fs::exists(path(shard, ".opt.grow"))) os::rename(path(shard, ".opt.grow"), path(shard, ".opt")); }
    write_ver(shard, newver); remove_file(path(shard, ".stg.grow")); invalidate_state(shard); return "";
  }
  // A replica of another model shape (not repaired yet after growth) must never compute: refuse instead of reading out of bounds.
  static std::string shape_err(WeightStore& ws, const Config& cf, const std::string& shard) {
    if (shard.size() < 2 || shard[0] != 'l' || !isdigit((unsigned char)shard[1])) return "";
    const int l = atoi(shard.c_str() + 1);
    if (shard_is_group(shard)) {   // a group shard: only its experts
      int gl = 0, gi = 0; shard_group(shard, gl, gi); const int e0 = gi * cf.egroup, e1 = std::min(cf.experts, (gi + 1) * cf.egroup); if (e0 >= cf.experts) return "no such group shard " + shard;
      for (int e : {e0, e1 - 1}) { const std::string n = ename(cf, gl, e, "w1"); if (!(ws.has(n + ".q") ? ws.numel(n + ".q") == q8::qfloats(cf.d, cf.ff) : ws.has(n) && ws.numel(n) == (size_t)cf.d * cf.ff)) return "shard " + shard + " has another shape than the model (a replica that has not been repaired yet?)"; }
      return "";
    }
    if (cf.moe()) {   // a router and E experts (float32 in every copy; in group shards: the router only), attention matrices float or int8
      const size_t dd = (size_t)cf.d; const std::string bad = "shard " + shard + " has another shape than the model (a replica that has not been repaired yet?)";
      auto expert_ok = [&]() { const std::string last = ename(cf, l, cf.experts - 1, "w1"), first = ename(cf, l, 0, "w1"); if (!(ws.has(last) || ws.has(last + ".q"))) return false; return ws.has(first + ".q") ? ws.numel(first + ".q") == q8::qfloats(cf.d, cf.ff) : ws.numel(first) == dd * cf.ff; };
      if (!(ws.has(lname(l, "router")) && ws.numel(lname(l, "router")) == dd * cf.experts && (cf.egroup > 0 || expert_ok()))) return bad;
      const std::string qkv = lname(l, "wqkv"); if (ws.has(qkv + ".q")) return ws.numel(qkv + ".q") == q8::qfloats(cf.d, cf.qkv_w()) && ws.numel(qkv + ".s") == q8::sfloats(cf.qkv_w()) ? "" : bad;
      return ws.numel(qkv) == dd * cf.qkv_w() ? "" : bad;
    }
    if (ws.has(lname(l, "w1") + ".q")) {   // an int8 copy: the sizes of the quantized matrices
      auto ok = [&](const char* part, int K, int N) { const std::string n = lname(l, part); return ws.has(n + ".q") && ws.numel(n + ".q") == q8::qfloats(K, N) && ws.numel(n + ".s") == q8::sfloats(N); };
      return ok("wqkv", cf.d, cf.qkv_w()) && ok("wo", cf.d, cf.d) && ok("w1", cf.d, cf.ff) && ok("w2", cf.ff, cf.d) && (!cf.llama() || ok("w3", cf.d, cf.ff)) ? "" : "shard " + shard + " has another shape than the model (an int8 copy of another model?)";
    }
    return ws.numel(lname(l, "w1")) == (size_t)cf.d * cf.ff && (!cf.llama() || ws.numel(lname(l, "w3")) == (size_t)cf.d * cf.ff) && ws.numel(lname(l, "wqkv")) == (size_t)cf.d * cf.qkv_w() && ws.numel(lname(l, "w2")) == (size_t)cf.ff * cf.d ? "" : "shard " + shard + " has another shape than the model (a replica that has not been repaired yet)";
  }

  // ====================== training ======================
  // Driven by `synczero dtrain`. A worker keeps nothing per batch except gradient accumulators: activations are RECOMPUTED in the
  // backward hop. Every call names the shard versions it expects, so a stale replica can never compute with old weights. An
  // optimizer update is STAGED (new weights + AdamW state in *.next files, here and on every replica) and only then COMMITTED, so
  // a failure never leaves the model half-updated: the step is aborted and redone.
  std::mutex tmu_; std::map<std::string, std::vector<float>> tgrad_;   // gradient accumulators by tensor name

  static std::vector<std::pair<std::string, long>> parse_specs(const std::string& list) {   // "l3@57,l4@57"
    std::vector<std::pair<std::string, long>> r; std::istringstream ls(list); std::string t;
    while (std::getline(ls, t, ',')) { auto at = t.find('@'); if (at != std::string::npos) r.emplace_back(t.substr(0, at), atol(t.c_str() + at + 1)); }
    return r;
  }
  std::string check_versions(const std::vector<std::pair<std::string, long>>& specs) {
    for (auto& [n, want] : specs) { long have_v = version(n); if (have_v != want) return "stale shard " + n + " (here v" + std::to_string(have_v) + ", expected v" + std::to_string(want) + ")"; }
    return "";
  }
  float* grad(const std::string& tensor, size_t n) { auto& v = tgrad_[tensor]; if (v.size() != n) v.assign(n, 0.f); return v.data(); }
  static QW q8_of(WeightStore& ws, const std::string& n) { return ws.has(n + ".q") ? QW{(const int8_t*)ws.data(n + ".q"), ws.data(n + ".s")} : QW{}; }
  static LayerW layer_ws(const Config& cf, WeightStore& ws, int l, bool front = false) { return layer_wq(cf, l, [&](const std::string& n) { return ws.data(n); }, [&](const std::string& n) { return q8_of(ws, n); }, front); }
  static LayerW group_ws(const Config& cf, WeightStore& ws, int l, int g) { return layer_wg(cf, l, g, [&](const std::string& n) { return ws.data(n); }, [&](const std::string& n) { return q8_of(ws, n); }); }   // float or int8, as the file has it
  static LayerW layer_weights(const Config& cf, WeightStore& ws, int l, bool front = false) { return layer_w(cf, l, [&](const std::string& n) { return ws.data(n); }, front); }
  LayerG layer_grads(const Config& cf, WeightStore& ws, int l, bool front = false) { return layer_g(cf, l, [&](const std::string& n) { return grad(n, ws.numel(n)); }, front); }
  static LayerW group_weights(const Config& cf, WeightStore& ws, int l, int g) { return layer_wg(cf, l, g, [&](const std::string& n) { return ws.data(n); }, [](const std::string&) { return QW{}; }); }
  LayerG group_grads(const Config& cf, WeightStore& ws, int l, int g) { return layer_gg(cf, l, g, [&](const std::string& n) { return grad(n, ws.numel(n)); }); }
  // What a hop of a chain takes in and gives out, in floats per row: d for the ordinary stream, moe_fw / moe_bw for the open record of a block whose experts are in group shards (src/model.hpp) when the hop
  // starts or ends in the middle of such a block. in / out: forward; bin / bout: backward (the gradient at the hop's output / input).
  struct HopW { int in, out, bin, bout; bool first_group, last_open; };
  static HopW hop_widths(const Config& cf, const std::vector<std::string>& names) {
    HopW h{cf.d, cf.d, cf.d, cf.d, false, false}; if (names.empty()) return h;
    h.first_group = shard_is_group(names.front()); const std::string& z = names.back(); int l = 0, g = 0;
    h.last_open = block_is_front(cf, z) || (shard_is_group(z) && (shard_group(z, l, g), g + 1 < cf.groups()));
    if (h.first_group) { h.in = moe_fw(cf); h.bout = moe_bw(cf); } if (h.last_open) { h.out = moe_fw(cf); h.bin = moe_bw(cf); }
    return h;
  }
  void clear_staged() {
    for (auto& e : fs::directory_iterator(o_.dir + "/shards")) if (e.path().extension() == ".next") fs::remove(e.path());
    std::lock_guard<std::mutex> lk(rmu_); std::error_code ec; if (!ramdir_.empty()) for (auto& e : fs::directory_iterator(ramdir_, ec)) if (e.path().extension() == ".next") fs::remove(e.path(), ec);
  }

  // ---- chained training steps (TCHAIN) -------------------------------------------------------------------------------------------------------------------
  // The trainer sends a micro-batch to the FIRST hop only. Each hop computes its part of the forward pass, hands the activation to the next hop itself (a nested
  // call: the trainer is not a relay) and, when the answer comes back (the losses and the gradient at the next hop's input), runs its part of the backward pass
  // from the input it kept (it simply lives in this call's frame). The reply to the caller is again "losses + gradient at my input". No lock is held while a
  // hop waits for the next one. Micro-batches are ordered at every hop by turnstiles - forward entries and backward entries each in micro-batch order - which is
  // what keeps every gradient sum in the order single-process training uses, so the weights are bit-identical for any number of micro-batches and hops.
  struct Turnstile {
    std::mutex m; std::condition_variable cv; long rid = 0; bool dead = false; std::map<std::array<int, 3>, int> n;   // n[group, hop, direction]: micro-batches that have left
    void reset(long r) { { std::lock_guard<std::mutex> lk(m); rid = r; dead = false; n.clear(); } cv.notify_all(); }
    void kill() { { std::lock_guard<std::mutex> lk(m); dead = true; } cv.notify_all(); }
    bool valid(long r) { std::lock_guard<std::mutex> lk(m); return r == rid && !dead; }
    bool wait(long r, int g, int h, int dir, int mb) { std::unique_lock<std::mutex> lk(m); cv.wait(lk, [&] { return dead || r != rid || n[{g, h, dir}] == mb; }); return !dead && r == rid; }
    void pass(long r, int g, int h, int dir) { { std::lock_guard<std::mutex> lk(m); if (r == rid) n[{g, h, dir}]++; } cv.notify_all(); }
  } turns_;
  // `rest`: the hops after this one, "name|host|port|specs;name|host|port|specs;..." ("-": this is the last hop). Errors are returned as "@node: reason" so the
  // trainer knows which worker to blame, however deep in the chain it happened.
  std::string chain_hop(const Config& cf, long rid, int g, int h, int m, int S, int T, unsigned scale_bits, unsigned long term, const std::string& lease, const std::string& specs, const std::string& rest, const std::string& in, std::string& out) {
    auto sp = parse_specs(specs); if (sp.empty()) return "no shards";
    if (S < 1 || T < 1 || T > cf.ctx) return "bad batch shape";
    const size_t rows = (size_t)S * T, d = cf.d; const bool has_emb = sp.front().first == "emb", last = rest == "-";
    std::vector<std::string> hn; for (auto& q : sp) if (q.first != "emb" && q.first != "head") hn.push_back(q.first); const HopW hw = hop_widths(cf, hn);
    const size_t isz = has_emb ? rows * 4 : rows * hw.in * 4;
    if (in.size() != isz + rows * 4) return "bad chain payload";   // [this hop's input][the targets, which travel along to the last hop]
    float scale; memcpy(&scale, &scale_bits, 4);
    if (last) {
      if (!turns_.wait(rid, g, h, 1, m)) return "stale attempt";
      std::string err = train_chain(2, cf, specs, S, T, scale, in, out, rid); turns_.pass(rid, g, h, 1); return err;   // head, loss and the first part of backward: TSTEP
    }
    const std::string hop_in = in.substr(0, isz), tgt = in.substr(isz);
    if (!turns_.wait(rid, g, h, 0, m)) return "stale attempt";
    std::string act, err = train_chain(0, cf, specs, S, T, 1.f, hop_in, act, rid); turns_.pass(rid, g, h, 0);
    if (!err.empty()) return err;
    const size_t semi = rest.find(';'); const std::string next = rest.substr(0, semi), after = semi == std::string::npos ? "-" : rest.substr(semi + 1);
    std::string f[4]; { size_t a = 0; for (int i = 0; i < 4; i++) { const size_t b = i < 3 ? next.find('|', a) : std::string::npos; f[i] = next.substr(a, b == std::string::npos ? std::string::npos : b - a); a = b == std::string::npos ? next.size() : b + 1; } }
    if (f[0].empty() || f[3].empty()) return "bad chain description";
    const std::string line = (term ? "@" + std::to_string(term) + " " : "") + (lease.empty() ? "" : "~" + lease + " ") + "TCHAIN " + std::to_string(cf.vocab) + " " + std::to_string(cf.d) + " " + std::to_string(cf.layers) + " " + std::to_string(cf.heads) + " " +
                             std::to_string(cf.ctx) + " " + ffs(cf) + " " + std::to_string(rid) + " " + std::to_string(g) + " " + std::to_string(h + 1) + " " + std::to_string(m) + " " + std::to_string(S) + " " +
                             std::to_string(T) + " " + std::to_string(scale_bits) + " " + f[3] + " " + after;
    const std::string pl = act + tgt;
    auto r = net::rpc(f[1], atoi(f[2].c_str()), line, &pl, 2000, 600000);   // the next hop does ITS forward, everything after it, and its backward; no lock of ours is held
    if (!r.ok) return r.line.rfind("ERR @", 0) == 0 ? r.line.substr(4) : "@" + f[0] + ": " + r.line.substr(0, 200);
    if (r.payload.size() != (size_t)S * 4 + rows * hw.bin * 4) return "@" + f[0] + ": bad reply size";
    if (!turns_.wait(rid, g, h, 1, m)) return "stale attempt";
    std::string dx; err = train_chain(1, cf, specs, S, T, scale, hop_in + r.payload.substr((size_t)S * 4), dx, rid); turns_.pass(rid, g, h, 1);
    if (!err.empty()) return err;
    out = r.payload.substr(0, (size_t)S * 4) + dx;   // the losses (from the last hop), then the gradient at this hop's input
    return "";
  }

  // mode 0 = forward only (TFWD: rows in -> rows out)   mode 1 = backward (TBWD: rows + dy in -> dx out)
  // mode 2 = chain ends with `head` (TSTEP: rows + targets in -> losses + dx out; loss and head backward happen here)
  // A chain starting with `emb` takes int32 tokens instead of rows and returns no dx. Sequences are processed one after the other, so
  // per tensor the gradient accumulates in the same order as in single-process training.
  std::string train_chain(int mode, const Config& cf, const std::string& list, int S, int T, float scale, const std::string& in, std::string& out, long rid = 0) {
    if (S < 1 || T < 1 || T > cf.ctx) return "bad batch shape";
    auto specs = parse_specs(list); if (specs.empty()) return "no shards";
    std::string err = check_versions(specs); if (!err.empty()) return err;
    std::vector<std::string> names; for (auto& sp : specs) names.push_back(sp.first);
    const int d = cf.d, ring = cf.layers + 2; const size_t rows = (size_t)S * T;
    const bool has_emb = names.front() == "emb", has_head = names.back() == "head";
    if ((mode == 2) != has_head) return mode == 2 ? "TSTEP needs a chain that ends with head" : "a chain with head must use TSTEP";
    const size_t k0 = has_emb ? 1 : 0, k1 = names.size() - (has_head ? 1 : 0);
    const HopW hw = hop_widths(cf, std::vector<std::string>(names.begin() + (long)k0, names.begin() + (long)k1)); const int Wf = hw.in;   // (the shards between emb and head decide what flows in and out)
    for (size_t k = k0; k < k1; k++) if (names[k].size() < 2 || names[k][0] != 'l' || !isdigit((unsigned char)names[k][1]) || atoi(names[k].c_str() + 1) >= cf.layers) return "bad shard " + names[k];
    size_t off = 0; std::vector<int32_t> tok, tg; std::vector<float> xin, dy;
    if (has_emb) { if (in.size() < rows * 4) return "bad token payload"; tok.resize(rows); memcpy(tok.data(), in.data(), rows * 4); off = rows * 4; for (int t : tok) if (t < 0 || t >= cf.vocab) return "token out of range"; }
    else { if (in.size() < rows * Wf * 4) return "bad activation payload"; xin.resize(rows * Wf); memcpy(xin.data(), in.data(), rows * Wf * 4); off = rows * Wf * 4; }
    if (mode == 1) { if (in.size() != off + rows * hw.bin * 4) return "bad gradient payload"; dy.resize(rows * hw.bin); memcpy(dy.data(), in.data() + off, rows * hw.bin * 4); }
    else if (mode == 2) { if (in.size() != off + rows * 4) return "bad target payload"; tg.resize(rows); memcpy(tg.data(), in.data() + off, rows * 4); for (int t : tg) if (t < 0 || t >= cf.vocab) return "target out of range"; }
    else if (in.size() != off) return "bad payload size";
    std::lock_guard<std::mutex> tl(tmu_);
    if (rid && !turns_.valid(rid)) return "stale attempt";   // a chain of an attempt that was aborted must not touch the gradients of the next one (TZERO/TABORT hold tmu_ while they change the attempt)
    std::vector<float> outx(mode == 0 ? rows * hw.out : !has_emb ? rows * hw.bout : 0), losses(mode == 2 ? S : 0);
    for (int s = 0; s < S; s++) {
      std::vector<float> x((size_t)T * d), rec; bool open = false;   // x: the ordinary stream; rec: the open record of a block whose experts are in group shards
      if (has_emb) { auto ls = cache_.acquire("emb#t", ring, err); if (!ls) return err; embed_forward(cf, ls.ws->data("tok_emb"), cf.llama() ? nullptr : ls.ws->data("pos_emb"), &tok[(size_t)s * T], T, x.data(), 0); }
      else if (hw.first_group) { rec.assign(xin.begin() + (long)((size_t)s * T * Wf), xin.begin() + (long)((size_t)(s + 1) * T * Wf)); open = true; }
      else memcpy(x.data(), &xin[(size_t)s * T * d], (size_t)T * d * 4);
      std::vector<LayerAct> acts(mode == 0 ? 1 : k1 - k0);   // forward-only keeps nothing; backward modes keep this sequence's activations
      for (size_t k = k0; k < k1; k++) {
        auto ls = cache_.acquire(names[k] + "#t", ring, err); if (!ls) return err;
        { const std::string se = shape_err(*ls.ws, cf, names[k]); if (!se.empty()) return se; }
        LayerAct& ac = acts[mode == 0 ? 0 : k - k0];
        if (shard_is_group(names[k])) {
          int gl = 0, gi = 0; shard_group(names[k], gl, gi); if (!open) return "a group shard needs the record of its block";
          const bool last = gi + 1 >= cf.groups(); moe_group_forward(cf, group_weights(cf, *ls.ws, gl, gi), gi * cf.egroup, std::min(cf.experts, (gi + 1) * cf.egroup), rec.data(), T, ac.moe, ac.xn2, last, x.data()); if (last) open = false;
        } else if (block_is_front(cf, names[k])) {
          if (open) return "a block cannot start inside another"; layer_forward(cf, layer_weights(cf, *ls.ws, atoi(names[k].c_str() + 1), true), x.data(), T, ac, true);
          rec.assign((size_t)T * moe_fw(cf), 0.f); std::vector<float> zero((size_t)T * d, 0.f); moe_pack(cf, ac.x1.data(), ac.xn2.data(), zero.data(), ac.moe, T, rec.data()); open = true;
        } else {
          if (open) return "a block cannot start inside another"; layer_forward(cf, layer_weights(cf, *ls.ws, atoi(names[k].c_str() + 1)), x.data(), T, ac);
        }
      }
      if (mode == 0) { memcpy(&outx[(size_t)s * T * hw.out], open ? (const void*)rec.data() : (const void*)x.data(), (size_t)T * hw.out * 4); continue; }
      std::vector<float> dx((size_t)T * d); MoeBack mb; bool bopen = false;
      if (mode == 2) {
        if (open) return "the head needs the closed stream";
        auto ls = cache_.acquire("head#t", ring, err); if (!ls) return err;
        losses[s] = head_loss_backward(cf, ls.ws->data("final_norm"), ls.ws->data("lm_head"), grad("final_norm", ls.ws->numel("final_norm")), grad("lm_head", ls.ws->numel("lm_head")),
                                       x.data(), &tg[(size_t)s * T], T, scale, dx.data());
      } else if (hw.last_open) { moe_back_unpack(cf, &dy[(size_t)s * T * hw.bin], T, mb); bopen = true; }
      else memcpy(dx.data(), &dy[(size_t)s * T * d], (size_t)T * d * 4);
      for (size_t k = k1; k-- > k0;) {
        auto ls = cache_.acquire(names[k] + "#t", ring, err); if (!ls) return err;
        { const std::string se = shape_err(*ls.ws, cf, names[k]); if (!se.empty()) return se; }
        int l = atoi(names[k].c_str() + 1); LayerAct& ac = acts[k - k0];
        if (shard_is_group(names[k])) {
          int gl = 0, gi = 0; shard_group(names[k], gl, gi); const bool last = gi + 1 >= cf.groups();
          if (!bopen) { if (!last) return "the gradient of a group shard must arrive as a record"; moe_back_start(cf, dx.data(), T, mb); bopen = true; }
          moe_experts_backward(cf, group_weights(cf, *ls.ws, gl, gi), group_grads(cf, *ls.ws, gl, gi), gi * cf.egroup, std::min(cf.experts, (gi + 1) * cf.egroup), ac.moe, mb, T);
        } else if (block_is_front(cf, names[k])) {
          if (!bopen) return "a block's shard needs the gradient record of its groups";
          layer_backward(cf, layer_weights(cf, *ls.ws, l, true), layer_grads(cf, *ls.ws, l, true), ac, mb.dy.data(), T, scale, &mb); memcpy(dx.data(), mb.dy.data(), (size_t)T * d * 4); bopen = false;
        } else layer_backward(cf, layer_weights(cf, *ls.ws, l), layer_grads(cf, *ls.ws, l), ac, dx.data(), T, scale);
      }
      if (has_emb) embed_backward(cf, grad("tok_emb", (size_t)cf.vocab * d), cf.llama() ? nullptr : grad("pos_emb", (size_t)cf.ctx * d), &tok[(size_t)s * T], dx.data(), T);
      else if (bopen) moe_back_pack(cf, mb, T, &outx[(size_t)s * T * hw.bout]);
      else memcpy(&outx[(size_t)s * T * d], dx.data(), (size_t)T * d * 4);
    }
    out.assign((const char*)losses.data(), losses.size() * 4); out.append((const char*)outx.data(), outx.size() * 4);
    return "";
  }

  // Stage the AdamW update of one shard (this node is its primary for the step): the new weights + optimizer state go to *.next
  // files here and, as one bundle, to every replica. Nothing becomes visible until TCOMMIT. `failed` lists replicas that did not take it.
  // The AdamW update of one shard from a gradient, staged next to the live files (*.next; nothing is visible until TCOMMIT). ONE function for the primary and for every
  // replica, so they cannot differ: AdamW is deterministic, so the same old state and the same gradient give the same new state, bit for bit. The new state is computed IN
  // PLACE (the weights in the loaded image, the moments in two vectors) and written straight from there, so it exists once in memory: 3x the shard's weights while it is
  // staged (it used to be 6x: the image, the moments and a serialised copy of each). `grad_of(tensor, n)` returns that tensor's gradient (nullptr if there is none).
  // Callers hold tmu_ and mu_.
  std::string update_and_stage(const Config& cf, const std::string& shard, long want_ver, long step, const AdamHyper& h, const std::function<const float*(const std::string&, size_t)>& grad_of) {
    auto specs = shard_specs(cf, shard); if (specs.empty()) return "unknown shard";
    const size_t nf = shard_numel(cf, shard);
    WeightStore ws; try { ws.load(path(shard, ".bin")); } catch (std::exception& e) { return e.what(); }
    std::vector<float> m(nf, 0.f), v(nf, 0.f);
    if (fs::exists(path(shard, ".opt"))) {
      long t0 = 0; if (!read_opt(path(shard, ".opt"), nf, t0, m, v)) return "corrupt optimizer state";
      if (t0 != step - 1) return "optimizer state is at step " + std::to_string(t0) + ", expected " + std::to_string(step - 1);
    }
    size_t off = 0;
    for (auto& sp : specs) { const size_t n = spec_numel(sp); const float* g = grad_of(sp.name, n); if (!g) return "no gradient for " + sp.name; adamw_tensor(ws.data(sp.name), g, &m[off], &v[off], n, h, adamw_decays(sp.name)); off += n; }
    if (!in_ram(shard) && o_.disk_quota && used() + ws.image_size() + 24 + 8 * nf > o_.disk_quota) return "quota exceeded (staging needs room for the new version next to the old)";
    char hdr[24]; memcpy(hdr, "SWOPT001", 8); const uint64_t tt = (uint64_t)step, n64 = nf; memcpy(hdr + 8, &tt, 8); memcpy(hdr + 16, &n64, 8);   // (the layout of make_opt)
    std::string err;
    if (!(err = write_parts(path(shard, ".bin.next"), {{ws.image(), ws.image_size()}})).empty() || !(err = write_parts(path(shard, ".opt.next"), {{hdr, 24}, {m.data(), nf * 4}, {v.data(), nf * 4}})).empty()) return err;
    std::ofstream(path(shard, ".stg.next")) << want_ver << " " << step << "\n"; return "";
  }
  bool in_ram(const std::string& s) { std::lock_guard<std::mutex> lk(rmu_); return ramset_.count(s) > 0; }
  // Stage the AdamW update of one shard (this node is its primary for the step). The replicas get the GRADIENT (1x the weights) instead of the new state (3x:
  // weights and both moments) and compute the same update themselves (TSTAGEGRAD); the sends start before the local update, so the two overlap. Nothing becomes
  // visible until TCOMMIT. `failed` lists replicas that did not take it (they are repaired afterwards).
  std::string stage_update(const Config& cf, const std::string& shard, long want_ver, long step, const AdamHyper& h, const std::vector<std::pair<std::string, int>>& reps, std::string& failed, const std::string& lease) {
    std::unique_lock<std::mutex> tl(tmu_);   // held for the local part only: waiting for the replicas below must not hold it, or two primaries that are replicas of each other's shards would wait for one another
    std::string err = check_versions({{shard, want_ver}}); if (!err.empty()) return err;
    auto specs = shard_specs(cf, shard); if (specs.empty()) return "unknown shard";
    std::string gpay; gpay.reserve(shard_numel(cf, shard) * 4);
    for (auto& sp : specs) { auto it = tgrad_.find(sp.name); if (it == tgrad_.end() || it->second.size() != spec_numel(sp)) return "no gradient for " + sp.name; gpay.append((const char*)it->second.data(), it->second.size() * 4); }
    unsigned b[5]; { const float f[5] = {h.lr, h.wd, h.b1, h.b2, h.clip_scale}; memcpy(b, f, 20); }
    const std::string line = (lease.empty() ? "" : "~" + lease + " ") + "TSTAGEGRAD " + std::to_string(cf.vocab) + " " + std::to_string(cf.d) + " " + std::to_string(cf.layers) + " " + std::to_string(cf.heads) + " " + std::to_string(cf.ctx) + " " + ffs(cf) + " " +
                             shard + "@" + std::to_string(want_ver) + " " + std::to_string(step) + " " + std::to_string(b[0]) + " " + std::to_string(b[1]) + " " + std::to_string(b[2]) + " " + std::to_string(b[3]) + " " + std::to_string(b[4]);
    std::vector<std::string> res(reps.size()); std::vector<std::thread> th;
    for (size_t i = 0; i < reps.size(); i++) th.emplace_back([&, i] { auto r = net::rpc(reps[i].first, reps[i].second, line, &gpay, 2000, 120000); if (!r.ok) res[i] = reps[i].first + ":" + std::to_string(reps[i].second) + "(" + r.line + ")"; });
    { std::lock_guard<std::mutex> lk(mu_);
      err = update_and_stage(cf, shard, want_ver, step, h, [&](const std::string& name, size_t n) -> const float* { auto it = tgrad_.find(name); return it != tgrad_.end() && it->second.size() == n ? it->second.data() : nullptr; }); }
    tl.unlock();
    for (auto& t : th) t.join();
    for (auto& r : res) if (!r.empty()) failed += (failed.empty() ? "" : " ") + r;
    return err;
  }
  // The OUTER step of islands (src/islands.hpp) at a shard holder: Nesterov momentum SGD on this shard's slice of the weighted pseudo-gradient. The momentum lives where Adam's first moment lives (the shard's `.opt`,
  // so it is replicated, snapshotted and backed up with the shard; the second moment stays as it is); `reset` starts it from zero (the first arrival of a coordinator). Staged like every update, committed by TCOMMIT.
  // The slice is the shard's tensors back to back (shard_specs order), float32. Callers hold tmu_ and mu_.
  std::string update_outer(const Config& cf, const std::string& shard, long want_ver, long step, float lr, float mom, float scale, bool reset, const std::string& slice) {
    auto specs = shard_specs(cf, shard); if (specs.empty()) return "unknown shard"; const size_t nf = shard_numel(cf, shard); if (slice.size() != nf * 4) return "the pseudo-gradient slice has the wrong size for " + shard;
    WeightStore ws; try { ws.load(path(shard, ".bin")); } catch (std::exception& e) { return e.what(); }
    std::vector<float> m(nf, 0.f), v(nf, 0.f);
    if (fs::exists(path(shard, ".opt"))) { long t0 = 0; if (!read_opt(path(shard, ".opt"), nf, t0, m, v)) return "corrupt optimizer state"; if (t0 != step - 1) return "optimizer state is at step " + std::to_string(t0) + ", expected " + std::to_string(step - 1); }
    if (reset) std::fill(m.begin(), m.end(), 0.f);
    const float* d = (const float*)slice.data(); size_t off = 0; for (auto& sp : specs) { const size_t n = spec_numel(sp); islands::outer_apply(ws.data(sp.name), &m[off], d + off, n, scale, lr, mom); off += n; }
    if (!in_ram(shard) && o_.disk_quota && used() + ws.image_size() + 24 + 8 * nf > o_.disk_quota) return "quota exceeded (staging needs room for the new version next to the old)";
    char hdr[24]; memcpy(hdr, "SWOPT001", 8); const uint64_t tt = (uint64_t)step, n64 = nf; memcpy(hdr + 8, &tt, 8); memcpy(hdr + 16, &n64, 8);
    std::string err;
    if (!(err = write_parts(path(shard, ".bin.next"), {{ws.image(), ws.image_size()}})).empty() || !(err = write_parts(path(shard, ".opt.next"), {{hdr, 24}, {m.data(), nf * 4}, {v.data(), nf * 4}})).empty()) return err;
    std::ofstream(path(shard, ".stg.next")) << want_ver << " " << step << "\n"; return "";
  }
  std::string stage_outer(const Config& cf, const std::string& shard, long want_ver, long step, unsigned lrb, unsigned momb, unsigned scb, bool reset, const std::string& slice, const std::vector<std::pair<std::string, int>>& reps, std::string& failed, const std::string& lease) {
    std::unique_lock<std::mutex> tl(tmu_); std::string err = check_versions({{shard, want_ver}}); if (!err.empty()) return err;
    float lr, mom, sc; memcpy(&lr, &lrb, 4); memcpy(&mom, &momb, 4); memcpy(&sc, &scb, 4);
    const std::string line = (lease.empty() ? "" : "~" + lease + " ") + "OUTERSTAGEREP " + std::to_string(cf.vocab) + " " + std::to_string(cf.d) + " " + std::to_string(cf.layers) + " " + std::to_string(cf.heads) + " " + std::to_string(cf.ctx) + " " + ffs(cf) + " " +
                             shard + "@" + std::to_string(want_ver) + " " + std::to_string(step) + " " + std::to_string(lrb) + " " + std::to_string(momb) + " " + std::to_string(scb) + " " + (reset ? "1" : "0");
    std::vector<std::string> res(reps.size()); std::vector<std::thread> th;
    for (size_t i = 0; i < reps.size(); i++) th.emplace_back([&, i] { auto r = net::rpc(reps[i].first, reps[i].second, line, &slice, 2000, 120000); if (!r.ok) res[i] = reps[i].first + ":" + std::to_string(reps[i].second) + "(" + r.line + ")"; });
    { std::lock_guard<std::mutex> lk(mu_); err = update_outer(cf, shard, want_ver, step, lr, mom, sc, reset, slice); }
    tl.unlock(); for (auto& t : th) t.join(); for (auto& r : res) if (!r.empty()) failed += (failed.empty() ? "" : " ") + r;
    return err;
  }
  std::string stage_from_gradient(const Config& cf, const std::string& shard, long base, long step, const AdamHyper& h, const std::string& gpay) {   // the replica's side of stage_update
    std::lock_guard<std::mutex> tl(tmu_); std::lock_guard<std::mutex> lk(mu_);
    std::string err = check_versions({{shard, base}}); if (!err.empty()) return err;
    auto specs = shard_specs(cf, shard); if (specs.empty()) return "unknown shard";
    if (gpay.size() != shard_numel(cf, shard) * 4) return "the gradient has the wrong size";
    std::map<std::string, size_t> off; size_t o = 0; for (auto& sp : specs) { off[sp.name] = o; o += spec_numel(sp); }
    return update_and_stage(cf, shard, base, step, h, [&](const std::string& name, size_t) -> const float* { return (const float*)gpay.data() + off.at(name); });
  }
  std::string stage_receive(const std::string& shard, long base, long step, const std::string& bundle) {   // replica side of stage_update
    std::lock_guard<std::mutex> tl(tmu_);
    std::string err = check_versions({{shard, base}}); if (!err.empty()) return err;
    std::string w, o; if (!split_bundle(bundle, w, o) || o.empty()) return "not a bundle";
    std::lock_guard<std::mutex> lk(mu_);
    if (o_.disk_quota && used() + bundle.size() > o_.disk_quota) return "quota exceeded (staging)";
    if (!(err = write_atomic(path(shard, ".bin.next"), w)).empty() || !(err = write_atomic(path(shard, ".opt.next"), o)).empty()) return err;
    std::ofstream(path(shard, ".stg.next")) << base << " " << step << "\n"; return "";
  }
  // Make the staged update of these shards the live one (rename, bump the version). Idempotent. Returns the shards it committed.
  std::string commit_staged(long step, const std::string& list) {
    std::lock_guard<std::mutex> tl(tmu_); std::lock_guard<std::mutex> lk(mu_);
    std::istringstream ls(list); std::string sh_, done;
    static const std::string skip = [] { const char* e = getenv("SYNCZERO_TEST_SKIP_COMMIT"); return std::string(e ? e : ""); }();   // (tests: "STEP:SHARD" - this node does not commit that shard at that step, as if the trainer had died before the message arrived)
    while (std::getline(ls, sh_, ',')) {
      { static bool fired = false; if (!fired && !skip.empty() && skip == std::to_string(step) + ":" + sh_) { fired = true; fprintf(stderr, "TEST: not committing %s at step %ld\n", sh_.c_str(), step); continue; } }   // (once: the repair commits the same step again)
      std::ifstream mf(path(sh_, ".stg.next")); long base = 0, st = 0;
      if (!(mf >> base >> st) || st != step) { if (fs::exists(path(sh_, ".bin"))) fprintf(stderr, "[worker %s] TCOMMIT step %ld: shard %s has %s\n", o_.name.c_str(), step, sh_.c_str(), mf ? ("a staged update for step " + std::to_string(st) + ", not " + std::to_string(step)).c_str() : "no staged update"); continue; }   // (a shard this node holds but cannot commit is said, so that a stuck commit explains itself)
      mf.close(); if (version(sh_) != base) { fprintf(stderr, "[worker %s] TCOMMIT step %ld: shard %s was staged on version %ld but is at %ld: dropped\n", o_.name.c_str(), step, sh_.c_str(), base, version(sh_)); for (const char* e : {".bin.next", ".opt.next", ".stg.next"}) fs::remove(path(sh_, e)); continue; }   // the shard moved on since this was staged: do not regress it
      replace_file(path(sh_, ".opt.next"), path(sh_, ".opt")); replace_file(path(sh_, ".bin.next"), path(sh_, ".bin"));
      write_ver(sh_, base + 1); remove_file(path(sh_, ".stg.next")); invalidate_state(sh_);
      for (auto it = tgrad_.begin(); it != tgrad_.end();) it = (shard_of(it->first) == sh_) ? tgrad_.erase(it) : std::next(it);
      done += (done.empty() ? "" : " ") + sh_;
    }
    ram_account();
    return done;
  }

  void handle(int fd) {
    net::Conn c(fd); net::set_timeout(fd, 30000);
    const int kind = net::accept_kind(c); if (kind == 0) return;   // (a caller from another machine must come through the secure channel)
    if (kind == 3) { hub_.serve_request(c); return; }               // a request to this node as a relay: CONNECT <key> or ACCEPT <token> (src/relay.hpp)
    for (int n = 0; n < 1000000; n++) { bool got = false; handle_one(c, got); if (!got) break; }   // MANY requests on one connection: a caller keeps its connection to this node for the next one (net::rpc's pool) - through a relay that saves a stream and a handshake each time
  }
  void handle_one(net::Conn& c, bool& got) {   // one request: read it, answer it (got: a request was read; false when the other end has closed or been silent for 30 s)
    std::string line, payload; if (!net::recv_msg(c, line, payload)) return; got = true;
    unsigned long req_term = 0; std::string req_lease;   // the leader term and the owner's lease the command carried (a chained training step passes both on to the next worker)
    if (!line.empty() && line[0] == '@') {   // a command from a master: "@<term> <command ...>". A deposed leader's commands are refused.
      const size_t sp = line.find(' '); const unsigned long t = strtoul(line.c_str() + 1, nullptr, 10); req_term = t;
      line = sp == std::string::npos ? "" : line.substr(sp + 1);
      std::lock_guard<std::mutex> lk(lmu_);
      if (t < leader_term_) { net::send_msg(c, "ERR stale-term " + std::to_string(leader_term_)); return; }
      if (t > leader_term_) { leader_term_ = t; if (t > cur_term_) { cur_term_ = t; voted_for_.clear(); persist_election(); } }
    }
    if (!line.empty() && line[0] == '~') {   // "~<lease> <command ...>": the owner's credential, for the commands that change the model
      const size_t sp = line.find(' '); req_lease = line.substr(1, sp == std::string::npos ? std::string::npos : sp - 1); line = sp == std::string::npos ? "" : line.substr(sp + 1);
    }
    std::istringstream is(line); std::string cmd, shard; is >> cmd >> shard;
    auto reply = [&](const std::string& l, const std::string& p = {}) { net::send_msg(c, l, p); };
    auto status = [&](const std::string& err, const std::string& ok) { reply(err.empty() ? "OK " + ok : "ERR " + err); };
    if (cmd == "RELAY") {   // this node as a relay: a node registers (and stays), or somebody asks how busy it is
      if (shard == "REGISTER") { hub_.serve_registration(c); return; }
      if (shard == "STATS") return reply("OK " + hub_.stats());
      return reply("ERR relay: unknown command");
    }
    if (cmd == "PING") { static const int delay = [] { const char* e = getenv("SYNCZERO_TEST_PING_DELAY_MS"); return e ? atoi(e) : 0; }(); if (delay > 0) std::this_thread::sleep_for(std::chrono::milliseconds(delay)); return reply("OK " + o_.name); }   // (the delay: tests make a node look far away)
    if (cmd == "PUT" || (cmd.size() > 1 && cmd[0] == 'T')) {   // training and push change the model: only the owner may. (A swarm without an owner key is open.)
      std::string pk, why; unsigned long seq; std::set<std::string> tr; { std::lock_guard<std::mutex> lk(lmu_); pk = owner_pk_; seq = seq_; tr = trainers_; }
      bool trainer_only = false;
      bool good = pk.empty() ? seq != 0 : leases_.check(pk, tr, req_lease, why, &trainer_only);
      if (!good && !pk.empty() && req_lease.rfind("L2.", 0) == 0 && why.find("not allowed to train") != std::string::npos) {   // a trainer this node has not heard of YET (the owner allowed it a moment ago: the state reaches the nodes with their heartbeats): ask the leader now, once a second at most
        static std::atomic<double> last_pull{0}; const double t = now_s(); if (t - last_pull.load() > 1.0) { last_pull = t; hello(); }
        { std::lock_guard<std::mutex> lk(lmu_); pk = owner_pk_; tr = trainers_; } good = leases_.check(pk, tr, req_lease, why, &trainer_only);
      }
      if (!good) return reply("ERR forbidden: " + (pk.empty() ? std::string("this node has not heard from its swarm yet") : why));
      if (trainer_only && (cmd == "PUT" || cmd == "TDPUT")) return reply("ERR forbidden: a trainer's credential is good for training only: this needs the owner's");   // (a trainer may not push weights over the model, nor change the corpus)
    }
    if (cmd.size() > 1 && cmd[0] == 'T' && cmd != "TVER" && cmd != "TINFO" && cmd != "TSNAPS" && cmd != "TDPUT") { last_train_ = now_s(); trim_needed_ = true; }   // training is going on
    if (cmd == "VOTE") {   // VOTE <term> <candidate> <candidate's state version>
      const unsigned long t = strtoul(shard.c_str(), nullptr, 10); std::string cand; unsigned long cseq = 0; is >> cand >> cseq;
      std::lock_guard<std::mutex> lk(lmu_);
      const bool leader_alive = last_ok_ > 0 && now_s() - last_ok_ < 3.0;   // I heard the leader a moment ago: do not help depose it
      const bool grant = o_.eligible && !leader_alive && t > cur_term_ && cseq >= seq_;   // one vote per term; a candidate with older state cannot win
      if (grant) { cur_term_ = t; voted_for_ = cand; persist_election(); }
      return reply(std::string("OK ") + (grant ? "granted " : "denied ") + std::to_string(cur_term_));
    }
    if (cmd == "LEADER") {   // LEADER <term> <id> <control host> <control port> <http host> <http port> <swarm>
      const unsigned long t = strtoul(shard.c_str(), nullptr, 10); std::string id, ch, hh, sw; int cp = 0, hp = 0; is >> id >> ch >> cp >> hh >> hp >> sw;
      std::lock_guard<std::mutex> lk(lmu_);
      if (t < leader_term_ || id == o_.name) return reply("OK ignored");
      // Two nodes that stand at the same moment - the whole swarm restarted at once, each sees only itself alive - both win a term of their own, the SAME term: two leaders. The master with the
      // smaller control port stays; the other yields (check_rival() applies the same rule to what the masters announce on the network, so both agree without a vote).
      const bool rival = child_ > 0 && child_term_ == t && cp != leader_port_;   // (while my master runs, the leader is me: leader_port_ is its control port)
      if (rival && leader_port_ < cp) { fprintf(stderr, "[worker %s] node %s also leads term %lu: I keep the master role (smaller control port)\n", net::disp(o_.name).c_str(), net::disp(id).c_str(), t); return reply("OK ignored"); }
      leader_term_ = t; if (t > cur_term_) { cur_term_ = t; voted_for_.clear(); persist_election(); }
      leader_host_ = ch; leader_port_ = cp; leader_http_ = hh + ":" + std::to_string(hp); last_ok_ = now_s(); elect_wait_ = 0;
      if (child_ > 0 && (child_term_ < t || rival)) { if (rival) fprintf(stderr, "[worker %s] node %s also leads term %lu and has the smaller control port: I end my master role and follow it\n", net::disp(o_.name).c_str(), net::disp(id).c_str(), t); os::kill_hard(child_); }   // somebody else leads now: end my own master role
      return reply("OK");
    }
    if (cmd == "WHO") { std::lock_guard<std::mutex> lk(lmu_); return reply("OK " + std::to_string(leader_term_) + " " + leader_host_ + ":" + std::to_string(leader_port_) + " " + leader_http_ + " " + swarm_id_); }
    if (cmd == "INIT") {   // INIT <shard> <seed> <model config> [<version> zero <optimizer step>]: the optional part creates a block grown into a running model
      uint64_t seed; Config cf; is >> seed >> cf.vocab >> cf.d >> cf.layers >> cf.heads >> cf.ctx >> FfTok{cf};
      long ver = 0, ostep = -1; std::string zero; is >> ver >> zero >> ostep;
      return status(init(shard, seed, cf, ver, zero == "zero", ostep), std::to_string(ver));
    }
    if (cmd == "GROWSTAGE") {   // GROWSTAGE <shard> <new version> <seed> <old config> <new config>: prepare this copy of the shard for the grown model (nothing changes yet)
      long nv = 0; uint64_t seed = 0; Config oc, nc; is >> nv >> seed >> oc.vocab >> oc.d >> oc.layers >> oc.heads >> oc.ctx >> FfTok{oc} >> nc.vocab >> nc.d >> nc.layers >> nc.heads >> nc.ctx >> FfTok{nc};
      std::lock_guard<std::mutex> tl(tmu_); std::lock_guard<std::mutex> lk(mu_); long ostep = -1; const std::string err = grow_stage(shard, nv, seed, oc, nc, ostep);
      return err.empty() ? reply("OK " + std::to_string(ostep)) : reply("ERR " + err);
    }
    if (cmd == "GROWCOMMIT") { long nv = 0; is >> nv; std::lock_guard<std::mutex> tl(tmu_); std::lock_guard<std::mutex> lk(mu_); const std::string err = grow_commit(shard, nv); return err.empty() ? reply("OK") : reply("ERR " + err); }
    if (cmd == "GROWABORT") { std::lock_guard<std::mutex> lk(mu_); for (const char* e : {".bin.grow", ".opt.grow", ".stg.grow"}) fs::remove(path(shard, e)); return reply("OK"); }
    if (cmd == "GET") {
      std::lock_guard<std::mutex> lk(mu_); if (!have(shard)) return reply("ERR no such shard");
      std::string w = read_nocache(path(shard, ".bin")), o = fs::exists(path(shard, ".opt")) ? read_nocache(path(shard, ".opt")) : "";
      return reply("OK " + std::to_string(version(shard)), o.empty() ? w : make_bundle(w, o));
    }
    if (cmd == "PUT") { long v; is >> v; return status(store(shard, v, payload), std::to_string(v)); }
    if (cmd == "TDPUT") { std::string hash; is >> hash; const std::string err = store_data(shard, hash, payload); return err.empty() ? reply("OK " + std::to_string(payload.size())) : reply("ERR " + err); }   // TDPUT <name> <hash> + the bytes: a chunk of the corpus (the owner's: the lease, like every T* command)
    if (cmd == "DGET") { size_t off = 0, len = 0; is >> off >> len; std::string out; return read_data(shard, off, len, out) ? reply("OK", out) : reply("ERR no such range of " + shard); }   // DGET <name> <offset> <length>: a range of a chunk (anybody may read, like GET)
    if (cmd == "DFETCH") {   // DFETCH <name> <host> <port> <size> <hash>: the leader orders a copy of a chunk from another node
      std::string h, hash; int p = 0; size_t size = 0; is >> h >> p >> size >> hash;
      if (!data::valid_name(shard) || size == 0 || size > (64u << 20) || hash.size() != 32) return reply("ERR bad request");
      { std::error_code ec; if (fs::exists(data_file(shard), ec) && fs::file_size(data_file(shard), ec) == size) return reply("OK have"); }
      auto r = net::rpc(h, p, "DGET " + shard + " 0 " + std::to_string(size), nullptr, 2000, 120000);
      if (!r.ok || r.payload.size() != size) return reply("ERR fetch of " + shard + " from " + h + ":" + std::to_string(p) + " failed: " + r.line.substr(0, 80));
      const std::string err = store_data(shard, hash, r.payload); return err.empty() ? reply("OK") : reply("ERR " + err);
    }
    // Erasure coding of the corpus (src/erasure.hpp, docs/DESIGN.md "Surviving churn"). Blocks of a group are the chunks, zero-padded to the length L of the longest; the parity blocks have that length.
    // The payload of both commands lists the blocks: "<index> <name> <size> <hash> <host:port,host:port,...>" per line (the holders that are alive).
    auto fetch_block = [&](const std::string& name, size_t size, const std::string& holders, std::string& out) {   // a whole chunk: from this disk, else from a holder
      if (read_data(name, 0, size, out)) return true;
      std::istringstream hs(holders); std::string h;
      while (std::getline(hs, h, ',')) { const size_t cp = h.rfind(':'); if (cp == std::string::npos) continue; auto r = net::rpc(h.substr(0, cp), atoi(h.c_str() + cp + 1), "DGET " + name + " 0 " + std::to_string(size), nullptr, 2000, 120000); if (r.ok && r.payload.size() == size) { out = r.payload; return true; } }
      return false; };
    if (cmd == "DENCODE") {   // DENCODE <K> <M> <L> <parity name 1> ... <parity name M>; payload: the K data blocks. The parity blocks are stored here; the reply lists them: "<name> <size> <hash>" per line.
      int K = 0, M = 0; size_t L = 0; try { K = std::stoi(shard); } catch (...) {} is >> M >> L; std::vector<std::string> outn; std::string o; while (is >> o) outn.push_back(o);
      if (K < 1 || M < 1 || K + M > 255 || L == 0 || L > (64u << 20) || (int)outn.size() != M) return reply("ERR bad request");
      for (auto& n : outn) if (!data::valid_name(n)) return reply("ERR bad parity name");
      std::vector<std::string> blocks((size_t)K); std::istringstream ps(payload); std::string ln; int got = 0;
      while (std::getline(ps, ln) && got < K) { std::istringstream ls(ln); int idx; std::string name, hash, hold; size_t size; if (!(ls >> idx >> name >> size >> hash >> hold) || idx < 0 || idx >= K || !data::valid_name(name) || size == 0 || size > L) return reply("ERR bad block line");
        std::string b; if (!fetch_block(name, size, hold, b)) return reply("ERR cannot fetch " + name); if (data::content_hash(b) != hash) return reply("ERR " + name + " does not match its hash"); b.resize(L, '\0'); blocks[(size_t)idx] = std::move(b); got++; }
      if (got != K) return reply("ERR the payload lists " + std::to_string(got) + " blocks, not " + std::to_string(K));
      std::vector<std::string> par; if (!erasure::encode(K, M, blocks, par)) return reply("ERR encode failed");
      std::string out; for (int j = 0; j < M; j++) { const std::string hash = data::content_hash(par[(size_t)j]); const std::string err = store_data(outn[(size_t)j], hash, par[(size_t)j]); if (!err.empty()) return reply("ERR " + err); out += outn[(size_t)j] + " " + std::to_string(par[(size_t)j].size()) + " " + hash + "\n"; }
      return reply("OK", out);
    }
    if (cmd == "DREBUILD") {   // DREBUILD <name> <index> <K> <M> <L> <size> <hash>; payload: the live blocks of the group. Fetches K of them, decodes, and stores the missing block here.
      int idx = 0, K = 0, M = 0; size_t L = 0, size = 0; std::string hash; is >> idx >> K >> M >> L >> size >> hash;
      if (!data::valid_name(shard) || K < 1 || M < 1 || K + M > 255 || idx < 0 || idx >= K + M || L == 0 || size == 0 || size > L || L > (64u << 20) || hash.size() != 32) return reply("ERR bad request");
      std::vector<std::pair<int, std::string>> have; std::istringstream ps(payload); std::string ln;
      while (std::getline(ps, ln) && (int)have.size() < K) { std::istringstream ls(ln); int bi; std::string name, bh, hold; size_t bs; if (!(ls >> bi >> name >> bs >> bh >> hold) || bi < 0 || bi >= K + M || bi == idx || !data::valid_name(name) || bs == 0 || bs > L) continue;
        std::string b; if (!fetch_block(name, bs, hold, b) || data::content_hash(b) != bh) continue; b.resize(L, '\0'); have.push_back({bi, std::move(b)}); }
      std::vector<std::string> data_blocks; if ((int)have.size() < K || !erasure::decode(K, M, have, data_blocks)) return reply("ERR fewer than " + std::to_string(K) + " readable blocks");
      std::string block; if (idx < K) { block = data_blocks[(size_t)idx]; block.resize(size); } else { std::vector<std::string> par; if (!erasure::encode(K, M, data_blocks, par)) return reply("ERR encode failed"); block = par[(size_t)(idx - K)]; }
      const std::string err = store_data(shard, hash, block); return err.empty() ? reply("OK rebuilt") : reply("ERR " + err);
    }
    if (cmd == "DDROP") { if (!data::valid_name(shard)) return reply("ERR bad data name"); std::error_code ec; fs::remove(data_file(shard), ec); data_removed(shard); return reply("OK"); }
    if (cmd == "FETCH") {
      std::string h; int p; is >> h >> p;
      auto r = net::rpc(h, p, "GET " + shard, nullptr, 2000, 120000);
      if (!r.ok) return reply("ERR fetch from " + h + ":" + std::to_string(p) + " failed: " + r.line);
      long v = atol(r.line.c_str() + 2); return status(store(shard, v, r.payload), std::to_string(v));
    }
    if (cmd == "DROP") { std::lock_guard<std::mutex> lk(mu_); ram_forget(shard); for (const char* e : {".ver", ".bin", ".opt"}) fs::remove(dpath(shard, e)); q8_forget(shard); cache_.invalidate_family(shard); ram_account(); return reply("OK"); }
    if (cmd == "END") { end_session(strtoull(shard.c_str(), nullptr, 10)); return reply("OK"); }
    if (cmd == "RUN") {
      uint64_t sid = strtoull(shard.c_str(), nullptr, 10); int pos, n; Config cf; std::string list;
      long epoch = -1; is >> pos >> n >> cf.vocab >> cf.d >> cf.layers >> cf.heads >> cf.ctx >> FfTok{cf} >> list >> epoch;   // epoch: the version of the model to compute with (absent: the live one)
      std::vector<char> allow; { std::string al; if ((is >> al) && al.size() > 1 && al[0] == 'A') { allow.assign((size_t)std::max(0, cf.experts), 0); for (int e = 0; e < cf.experts; e++) { const size_t at = 1 + (size_t)(e / 8) * 2; if (at + 2 <= al.size()) { const int byte = (int)strtol(al.substr(at, 2).c_str(), nullptr, 16); allow[e] = (byte >> (e % 8)) & 1; } } } }   // (A<hex>: the experts this request may use)
      std::string out, err; auto t0 = std::chrono::steady_clock::now(); MoeAllowScope allow_scope(allow.empty() ? nullptr : &allow);
      try { err = run(cf, sid, pos, n, list, payload, out, epoch); } catch (std::exception& e) { err = e.what(); }
      { static const bool fault = [] { const char* e = getenv("SYNCZERO_TEST_FAULT"); return e && std::string(e) == "wrong_compute"; }(); if (fault && out.size() >= 4) out[0] ^= 1; }   // (tests: a node that computes wrongly - the lowest bit of the first float)
      long us = (long)std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
      return err.empty() ? reply("OK " + std::to_string(us), out) : reply("ERR " + err);   // OK reply carries compute time (us)
    }
    if (cmd == "RUNY") {   // RUNY <vocab d layers heads ctx ff> <group shards> <rows> <epoch>: the experts' outputs for the rows of an open record (payload)
      Config cf; cf.vocab = atoi(shard.c_str()); int R = 0; std::string list; long epoch = -1; is >> cf.d >> cf.layers >> cf.heads >> cf.ctx >> FfTok{cf} >> list >> R >> epoch;
      std::string out, err; auto t0 = std::chrono::steady_clock::now();
      try { err = run_ys(cf, list, R, payload, out, epoch); } catch (std::exception& e) { err = e.what(); }
      long us = (long)std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
      return err.empty() ? reply("OK " + std::to_string(us), out) : reply("ERR " + err);
    }
    if (cmd == "RUNB") {
      Config cf; cf.vocab = atoi(shard.c_str()); int B = 0; std::string list;
      long epoch = -1; is >> cf.d >> cf.layers >> cf.heads >> cf.ctx >> FfTok{cf} >> list >> B >> epoch;
      std::string out, err; auto t0 = std::chrono::steady_clock::now();
      try { err = run_batch(cf, list, B, payload, out, epoch); } catch (std::exception& e) { err = e.what(); }
      long us = (long)std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
      return err.empty() ? reply("OK " + std::to_string(us), out) : reply("ERR " + err);
    }
    if (cmd == "TFWD" || cmd == "TBWD" || cmd == "TSTEP") {
      Config cf; cf.vocab = atoi(shard.c_str()); std::string list; int S = 0, T = 0; unsigned sb = 0;
      is >> cf.d >> cf.layers >> cf.heads >> cf.ctx >> FfTok{cf} >> list >> S >> T; if (cmd == "TSTEP" || cmd == "TBWD") is >> sb;   // (TBWD: the batch scale, for the balancing term of a mixture of experts; an older trainer sends none: 0, no term)
      float scale; memcpy(&scale, &sb, 4);
      std::string out, err; auto t0 = std::chrono::steady_clock::now();
      try { err = train_chain(cmd == "TFWD" ? 0 : cmd == "TBWD" ? 1 : 2, cf, list, S, T, scale, payload, out); } catch (std::exception& e) { err = e.what(); }
      long us = (long)std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
      return err.empty() ? reply("OK " + std::to_string(us), out) : reply("ERR " + err);
    }
    if (cmd == "TCHAIN") {   // TCHAIN <vocab d layers heads ctx ff> <attempt> <group> <hop> <micro-batch> <S> <T> <scale bits> <this hop's shards@versions> <the hops after it | ->
      Config cf; cf.vocab = atoi(shard.c_str()); long rid = 0; int g = 0, h = 0, m = 0, S = 0, T = 0; unsigned sb = 0; std::string specs, rest;
      is >> cf.d >> cf.layers >> cf.heads >> cf.ctx >> FfTok{cf} >> rid >> g >> h >> m >> S >> T >> sb >> specs >> rest;
      std::string out, err; try { err = chain_hop(cf, rid, g, h, m, S, T, sb, req_term, req_lease, specs, rest, payload, out); } catch (std::exception& e) { err = e.what(); }
      if (!err.empty() && err[0] != '@') err = "@" + o_.name + ": " + err;
      return err.empty() ? reply("OK", out) : reply("ERR " + err);
    }
    if (cmd == "TCHAIND") {   // TCHAIND <the TCHAIN arguments>: the same, but the payload only DESCRIBES the windows (one line per sequence) and this node fetches their bytes from the holders of the data shards
      Config cf; cf.vocab = atoi(shard.c_str()); long rid = 0; int g = 0, h = 0, m = 0, S = 0, T = 0; unsigned sb = 0; std::string specs, rest;
      is >> cf.d >> cf.layers >> cf.heads >> cf.ctx >> FfTok{cf} >> rid >> g >> h >> m >> S >> T >> sb >> specs >> rest;
      std::string in, out, err;
      try { if (S < 1 || T < 1 || T > cf.ctx) err = "bad batch shape"; else err = windows_input(S, T, payload, in); if (err.empty()) err = chain_hop(cf, rid, g, h, m, S, T, sb, req_term, req_lease, specs, rest, in, out); } catch (std::exception& e) { err = e.what(); }
      if (!err.empty() && err[0] != '@') err = "@" + o_.name + ": " + err;
      return err.empty() ? reply("OK", out) : reply("ERR " + err);
    }
    if (cmd == "TGRADGET") {   // TGRADGET <shard>: this node's partial gradient of the shard (records: u32 name length, name, u64 count, floats); it is dropped here: the total is built on the first data-parallel group's node
      std::lock_guard<std::mutex> tl(tmu_); std::string out;
      for (auto it = tgrad_.begin(); it != tgrad_.end();) {
        if (shard_of(it->first) != shard) { ++it; continue; }
        const uint32_t nl = (uint32_t)it->first.size(); const uint64_t n = it->second.size();
        out.append((const char*)&nl, 4); out += it->first; out.append((const char*)&n, 8); out.append((const char*)it->second.data(), n * 4); it = tgrad_.erase(it);
      }
      return out.empty() ? reply("ERR no gradient for " + shard) : reply("OK", out);
    }
    if (cmd == "TGRADADD") {   // TGRADADD <shard> + the payload of a TGRADGET: add it, element by element, to the gradient held here (the caller fixes the order of the additions)
      std::lock_guard<std::mutex> tl(tmu_); size_t o = 0;
      while (o + 4 <= payload.size()) {
        uint32_t nl; memcpy(&nl, &payload[o], 4); o += 4; if (o + nl + 8 > payload.size()) return reply("ERR short gradient");
        const std::string name(&payload[o], nl); o += nl; uint64_t n; memcpy(&n, &payload[o], 8); o += 8; if (o + n * 4 > payload.size()) return reply("ERR short gradient");
        auto it = tgrad_.find(name); if (it == tgrad_.end() || it->second.size() != n) return reply("ERR gradient mismatch for " + name);
        for (uint64_t i = 0; i < n; i++) { float g; memcpy(&g, &payload[o + i * 4], 4); it->second[i] += g; }
        o += n * 4;
      }
      return reply("OK");
    }
    if (cmd == "TNORM") {   // sum of squares of every gradient tensor held here (double, printed exactly)
      std::lock_guard<std::mutex> tl(tmu_); std::string o; char buf[64];
      for (auto& [n, g] : tgrad_) { snprintf(buf, sizeof buf, " %.17g %016llx\n", grad_sumsq(g.data(), g.size()), (unsigned long long)fnv_bytes(g.data(), g.size() * 4)); o += n + buf; }
      return reply("OK", o);
    }
    if (cmd == "TRAMON") {   // TRAMON <shard,shard,...>: keep these shards' training state in RAM; payload "<shard> ram|disk|missing" per line
      std::lock_guard<std::mutex> tl(tmu_); std::lock_guard<std::mutex> lk(mu_); std::string out; std::istringstream ls(shard); std::string sn;
      while (std::getline(ls, sn, ',')) if (!sn.empty()) out += sn + " " + ram_enter(sn) + "\n";
      ram_account(); return reply("OK", out);
    }
    if (cmd == "TSNAP") {   // TSNAP <step> [final]: write every RAM-resident shard to disk as a snapshot set; refused when the write budget is used up, unless it is the final one
      std::string fin; is >> fin;
      std::lock_guard<std::mutex> tl(tmu_); std::lock_guard<std::mutex> lk(mu_); std::string done; const std::string err = snap_write(atol(shard.c_str()), done, fin == "final");
      return err.empty() ? reply("OK", done) : reply("ERR " + err);
    }
    if (cmd == "TPROMOTE") {   // TPROMOTE <step>: the snapshot of <step> (complete on every node) becomes the live disk copy: the published version is also what a restart or a new leader sees
      std::lock_guard<std::mutex> tl(tmu_); std::lock_guard<std::mutex> lk(mu_); std::string done; const std::string err = snap_promote(atol(shard.c_str()), done);
      return err.empty() ? reply("OK", done) : reply("ERR " + err);
    }
    if (cmd == "TSNAPGC") { long grace = 0; is >> grace; std::lock_guard<std::mutex> lk(mu_); snap_floor_ = atol(shard.c_str()); snap_grace_ = grace; snap_pending_ = snap_gc(snap_floor_, grace) > 0; return reply("OK"); }   // TSNAPGC <step> [<grace s>]: delete the sets older than <step>, except the younger than <grace> seconds
    if (cmd == "TSNAPS") { std::lock_guard<std::mutex> lk(mu_); std::string o; for (auto& [sn, st, v] : snap_list()) o += sn + " " + std::to_string(st) + " " + std::to_string(v) + "\n"; return reply("OK", o); }
    if (cmd == "TRESTORE") {   // TRESTORE <step>: that snapshot becomes the live disk state and RAM mode ends (step -1: just end it)
      std::lock_guard<std::mutex> tl(tmu_); std::lock_guard<std::mutex> lk(mu_); std::string done; const std::string err = snap_restore(atol(shard.c_str()), done);
      return err.empty() ? reply("OK", done) : reply("ERR " + err);
    }
    if (cmd == "TZERO" || cmd == "TABORT") {   // TZERO <attempt>: a clean slate for a new attempt of a step; TABORT: the attempt is dead (chains still running for it stop at their next turnstile)
      if (cmd == "TABORT") turns_.kill();
      std::lock_guard<std::mutex> tl(tmu_); std::lock_guard<std::mutex> lk(mu_); tgrad_.clear(); clear_staged();
      if (cmd == "TZERO") turns_.reset(atol(shard.c_str()));
      return reply("OK");
    }
    if (cmd == "MOESTATS") {   // the experts' load on this node: "<layer> <expert> <token slots>" per line, since the program started
      std::string o; { MoeStats& st = moe_stats(); std::lock_guard<std::mutex> lk(st.mu); for (auto& [l, v] : st.slots) for (size_t e = 0; e < v.size(); e++) o += std::to_string(l) + " " + std::to_string(e) + " " + std::to_string(v[e]) + "\n"; }
      return reply("OK", o);
    }
    if (cmd == "TVER") {   // payload: "<shard> <version>" per line - the TRUE state (the master's view is a heartbeat old)
      std::lock_guard<std::mutex> lk(mu_); std::string o;
      for (auto& sh_ : present_shards()) { long v = version(sh_); if (v >= 0) o += sh_ + " " + std::to_string(v) + "\n"; }
      return reply("OK", o);
    }
    if (cmd == "TINFO") {   // "OK <version> <optimizer step or -1>"
      std::lock_guard<std::mutex> lk(mu_); long t = -1;
      if (fs::exists(path(shard, ".opt"))) { std::string o = read_nocache(path(shard, ".opt")); if (o.size() >= 24) { uint64_t tt; memcpy(&tt, o.data() + 8, 8); t = (long)tt; } }
      return reply("OK " + std::to_string(version(shard)) + " " + std::to_string(t));
    }
    if (cmd == "TSTAGE") {   // TSTAGE <cfg..> <shard@ver> <step> <lr> <wd> <b1> <b2> <clip (float bits)> [replica host:port ...]
      Config cf; cf.vocab = atoi(shard.c_str()); std::string spec; long step = 0; unsigned b[5] = {0, 0, 0, 0, 0};
      is >> cf.d >> cf.layers >> cf.heads >> cf.ctx >> FfTok{cf} >> spec >> step >> b[0] >> b[1] >> b[2] >> b[3] >> b[4];
      float f[5]; memcpy(f, b, 20); AdamHyper h{f[0], f[1], f[2], f[3], f[4], (int)step};
      std::vector<std::pair<std::string, int>> reps; std::string r; while (is >> r) { auto c = r.rfind(':'); if (c != std::string::npos) reps.emplace_back(r.substr(0, c), atoi(r.c_str() + c + 1)); }
      auto at = spec.find('@'); std::string sh_ = spec.substr(0, at), failed, err;
      try { err = stage_update(cf, sh_, atol(spec.c_str() + at + 1), step, h, reps, failed, req_lease); } catch (std::exception& e) { err = e.what(); }
      return err.empty() ? reply("OK", failed) : reply("ERR " + err);   // payload = replicas that could not take the staged update
    }
    if (cmd == "TSTAGEGRAD") {   // TSTAGEGRAD <cfg..> <shard@ver> <step> <lr> <wd> <b1> <b2> <clip (float bits)> + the shard's gradient as payload: a replica computes the same update as the primary
      Config cf; cf.vocab = atoi(shard.c_str()); std::string spec; long step = 0; unsigned b[5] = {0, 0, 0, 0, 0};
      is >> cf.d >> cf.layers >> cf.heads >> cf.ctx >> FfTok{cf} >> spec >> step >> b[0] >> b[1] >> b[2] >> b[3] >> b[4];
      float f[5]; memcpy(f, b, 20); AdamHyper h{f[0], f[1], f[2], f[3], f[4], (int)step};
      const auto at = spec.find('@'); std::string err;
      try { err = stage_from_gradient(cf, spec.substr(0, at), atol(spec.c_str() + at + 1), step, h, payload); } catch (std::exception& e) { err = e.what(); }
      return err.empty() ? reply("OK") : reply("ERR " + err);
    }
    if (cmd == "OUTERSTAGE" || cmd == "OUTERSTAGEREP") {   // <cfg..> <shard@ver> <step> <lr> <momentum> <scale (float bits)> <reset 0|1> [replica host:port ...] + the shard's slice of the pseudo-gradient as payload
      Config cf; cf.vocab = atoi(shard.c_str()); std::string spec; long step = 0; unsigned b[3] = {0, 0, 0}; int reset = 0;
      is >> cf.d >> cf.layers >> cf.heads >> cf.ctx >> FfTok{cf} >> spec >> step >> b[0] >> b[1] >> b[2] >> reset;
      std::vector<std::pair<std::string, int>> reps; std::string r; while (is >> r) { auto c = r.rfind(':'); if (c != std::string::npos) reps.emplace_back(r.substr(0, c), atoi(r.c_str() + c + 1)); }
      const auto at = spec.find('@'); std::string sh_ = spec.substr(0, at), failed, err; const long ver = atol(spec.c_str() + at + 1);
      try {
        if (cmd == "OUTERSTAGE") err = stage_outer(cf, sh_, ver, step, b[0], b[1], b[2], reset != 0, payload, reps, failed, req_lease);
        else { float lr, mom, sc; memcpy(&lr, &b[0], 4); memcpy(&mom, &b[1], 4); memcpy(&sc, &b[2], 4); std::lock_guard<std::mutex> tl(tmu_); std::lock_guard<std::mutex> lk(mu_); err = check_versions({{sh_, ver}}); if (err.empty()) err = update_outer(cf, sh_, ver, step, lr, mom, sc, reset != 0, payload); }
      } catch (std::exception& e) { err = e.what(); }
      return err.empty() ? reply("OK", failed) : reply("ERR " + err);   // payload = replicas that could not take the staged update
    }
    if (cmd == "TSTAGEPUT") { long base = 0, step = 0; is >> base >> step; std::string err = stage_receive(shard, base, step, payload); return err.empty() ? reply("OK") : reply("ERR " + err); }
    if (cmd == "TCOMMIT") { std::string list; is >> list; return reply("OK", commit_staged(atol(shard.c_str()), list)); }   // payload = shards committed here
    reply("ERR unknown command");
  }
};

}  // namespace swarm
