// Training over slow links: ISLANDS (docs/DESIGN.md, "Islands"; EXPERIMENTAL, off unless asked for). An island is a process that holds a FULL replica of the model and trains it locally for H steps; only the CHANGE of its
// weights (the pseudo-gradient) goes to the coordinator, int8-compressed if you like, and the coordinator's OUTER step (Nesterov momentum SGD) moves the shared weights. Communication happens every H steps instead of every
// step: 25 to 100 times less (tests/islands_spike.cpp measured what it costs in loss).
//   synczero islands serve --master HOST:PORT --islands N [--port 7200] [--allow KEY,...|--allow-any] [--publish-every K]    the COORDINATOR: pulls the swarm's model, applies the outer steps, publishes it back
//   synczero island --coordinator HOST:PORT --data FILE [--local-steps 25] [--rounds R]                                        an ISLAND (any machine that can reach the coordinator; byte-level or tokenizer models)
// This first version applies the outer step at the coordinator (the owner's machine), as the leader's side of the plan; the shard holders can take it over later without changing what an island does.
// Protocol (over the secure channel, src/secure.hpp; the island checks the coordinator's key if it is given one):
//   ISLAND HELLO <id>                      -> OK <vocab d layers heads ctx ff> <version>   payload: the tokenizer (empty: byte-level)
//   ISLAND PULL                            -> OK <version>                                  payload: every tensor, float32, in model_specs order
//   ISLAND PUSH <base version> f32 <tokens>   (float32 only: a coordinator refuses q8, which older versions sent - int8 is for inference only)  payload: base - theta per tensor   -> OK <new version> <staleness> <scale>
// An arrival is applied AS IT ARRIVES with weight 1/N / (1 + staleness)^alpha (staleness: how many outer steps happened since the weights it started from were pulled). Every arrival is logged.
#pragma once
#include <condition_variable>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include "bpe.hpp"
#include "island_core.hpp"
#include "model.hpp"
#include "net.hpp"
#include "train.hpp"

namespace swarm::islands {
// ---- the outer step of islands at the shard holders (docs/DESIGN.md, "Islands") -------------------------------------------------------------------------------------------------------------------------------
// A standing run in OUTER mode takes no corpus and computes no gradient: every step is the next ARRIVAL of an island - its pseudo-gradient, split by shard and staged on the shard's holders (OUTERSTAGE: the Nesterov step
// with its momentum in the shard's .opt), committed with the same TCOMMIT as training. So it has the lease on the training mode, the working state in the workers' RAM, snapshots (the model is served at the last one),
// repair of a torn commit and recovery after a change of leader - all of the trainer's. The island front (src/islands.hpp, HolderFront) is where arrivals come from and replies go to.
// WHO DID THE WORK behind an arrival that an aggregator combined: "who=tokens|who=tokens" (who: a node key of 64 hex characters or "web:" + a browser ID). Only an aggregator
// (a pusher that is not itself a browser) may attribute; the tokens are scaled so that they never add up to more than the arrival's own tokens.
inline bool attr_who_ok(const std::string& w) { if (w.size() == 64) { for (char c : w) if (!isxdigit((unsigned char)c)) return false; return true; } return w.rfind("web:", 0) == 0 && w.size() >= 12 && w.size() <= 68 && net::valid_web_id(w.substr(4)); }
inline std::string make_attr(const std::map<std::string, double>& m) { std::string o; size_t n = 0; for (auto& kv : m) { if (kv.second < 1 || !attr_who_ok(kv.first) || ++n > 64) continue; char b[32]; snprintf(b, sizeof b, "=%.0f", kv.second); o += (o.empty() ? "" : "|") + kv.first + b; } return o; }
inline std::vector<std::pair<std::string, double>> parse_attr(const std::string& s, double cap) {
  std::vector<std::pair<std::string, double>> r; double sum = 0; size_t i = 0;
  while (i < s.size() && r.size() < 64) { size_t j = s.find('|', i); if (j == std::string::npos) j = s.size(); const std::string e = s.substr(i, j - i); i = j + 1; const size_t q = e.rfind('='); if (q == std::string::npos) continue;
    const std::string w = e.substr(0, q); const double t = atof(e.c_str() + q + 1); if (!attr_who_ok(w) || !(t >= 1) || t > 1e12) continue; r.push_back({w, t}); sum += t; }
  if (sum > cap && sum > 0) for (auto& x : r) x.second *= cap / sum;
  return r;
}
// Tell the token accounts who earned `tokens` (x `w`): the contributors named by an aggregator, or else the pusher itself.
inline void credit_who(const std::function<void(const std::string&, double)>& on_earn, const std::string& peer, const std::string& attr, double tokens, double w) {
  if (!on_earn) return; if (!attr.empty() && peer.rfind("web:", 0) != 0) { const auto r = parse_attr(attr, tokens); if (!r.empty()) { for (auto& x : r) on_earn(x.first, x.second * w); return; } }
  on_earn(peer, tokens * w);
}
struct OuterArrival { std::string attr;  /* who did the work, when an aggregator combined it (see attr_who_ok) */  std::string payload, fmt, peer; long base = 0; double tokens = 0; long members = 1; /* an aggregator sends the mean of this many helpers */ std::string part = "all"; bool weighted = false; /* several arrivals already combined and weighted by the front: the trainer applies it at scale 1 */ };
struct OuterFeed {
  virtual ~OuterFeed() {}
  virtual bool next(OuterArrival& a, int wait_ms) = 0;                                                     // the next arrival, in the order they came (waits up to wait_ms)
  virtual void applied(const OuterArrival& a, long version, long stale, float scale) = 0;                  // it is part of the model now
  virtual void refused(const OuterArrival& a, const std::string& why) = 0;                                 // not applied, and the island should pull again (too stale)
  virtual void failed(const OuterArrival& a, const std::string& why) = 0;                                  // not applied (a step that could not be completed)
  virtual void snapshot(long step) = 0;                                                                    // the swarm's served model is now the one of this step
};
struct OuterParams { float lr = 1.f, mom = 0.5f, alpha = 0.5f; int islands = 2; long max_stale = 0; };



// ---- the coordinator -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class Coordinator {
 public:
  Coordinator(Config c, Getter weights, int islands, float outer_lr, float momentum, float alpha, std::string tokenizer = "")
      : c_(c), w_(std::move(weights)), n_((float)std::max(1, islands)), lr_(outer_lr), mom_(momentum), alpha_(alpha), tok_(std::move(tokenizer)) { for (auto& s : model_specs(c_)) v_[s.name].assign(spec_numel(s), 0.f); }
  std::function<void(const std::string& who, double tokens)> on_earn;   // TOKEN ACCOUNTS: told of every update that was integrated, with the tokens it trained (weighted by how old it was)
  WorkPlan plan;   // which part (expert) the next island is asked to train (docs/DAYNIGHT.md)
  long max_stale = 0;   // an arrival that started from weights more than this many outer steps old is refused (the island pulls again): 0 = no limit
  std::set<std::string> allow; bool allow_any = false, allow_web = false, allow_q8 = false;   /* allow_q8: only to replay old kept arrivals */ std::function<void(const std::string&)> log = [](const std::string&) {}; std::string delta_dir;   // delta_dir: keep every arrival's payload (a run can be replayed from them)
  long version() { std::lock_guard<std::mutex> lk(mu_); return version_; }
  long arrivals() { std::lock_guard<std::mutex> lk(mu_); return arrivals_; }
  double tokens() { std::lock_guard<std::mutex> lk(mu_); return tokens_; }
  std::mutex& mutex() { return mu_; }
  const Config& config() const { return c_; }
  // One request. `peer`: the key of the other end (hex; empty: an unsecured connection). Returns the reply line; `out` the reply's payload.
  std::string handle(const std::string& line, const std::string& payload, const std::string& peer, std::string& out) {
    out.clear(); std::istringstream is(line); std::string a, cmd; is >> a >> cmd; if (a != "ISLAND") return "ERR not an island request";
    if (!allow_any && !(allow_web && peer.rfind("web:", 0) == 0) && !(peer.size() == 64 && allow.count(peer))) { log("refused " + (peer.empty() ? std::string("an unsecured connection") : "the key " + peer) + " (the owner allows it with --allow " + (peer.empty() ? "KEY" : peer) + ")"); return peer.empty() ? "ERR not allowed: this connection is not secured, so there is no key to check (between two machines it always is; on ONE machine set SYNCZERO_SECURE=always on both sides)" : "ERR not allowed: your key is '" + peer + "'; the owner adds it with --allow " + peer; }
    if (cmd == "HELLO") { std::string id; is >> id; std::lock_guard<std::mutex> lk(mu_); out = tok_; log("island " + id + " (" + peer.substr(0, 16) + ") joined at version " + std::to_string(version_)); return "OK " + std::to_string(c_.vocab) + " " + std::to_string(c_.d) + " " + std::to_string(c_.layers) + " " + std::to_string(c_.heads) + " " + std::to_string(c_.ctx) + " " + ffs(c_) + " " + std::to_string(version_); }
    if (cmd == "PULL") { std::lock_guard<std::mutex> lk(mu_); out = pack_weights(c_, [&](const std::string& n) { return (const float*)w_(n); }); long unit = 0; const std::string part = plan.assign(unit); return "OK " + std::to_string(version_) + " " + part + " " + std::to_string(unit); }
    if (cmd == "PUSH") {
      long base = -1, members = 1; std::string fmt, part = "all"; double tokens = 0; std::string attr; is >> base >> fmt >> tokens >> members >> part >> attr; if (members < 1) members = 1; if (!valid_part(c_, part)) return "ERR unknown part: " + part; Tensors d;
      if (fmt != "f32" && !(fmt == "q8" && allow_q8)) return "ERR format: float32 only - training is float32 everywhere, int8 is for inference only";
      if (!decode_delta(c_, payload, fmt == "q8", d, part)) return "ERR the pseudo-gradient has the wrong size for this model";
      std::lock_guard<std::mutex> lk(mu_); if (base < 0 || base > version_) return "ERR unknown base version";
      const long stale = version_ - base; if (max_stale > 0 && stale > max_stale) { char eb[160]; snprintf(eb, sizeof eb, "arrival from %.16s refused: it started %ld outer steps ago (limit %ld)", peer.c_str(), stale, max_stale); log(eb); return "ERR stale: your weights are " + std::to_string(stale) + " outer steps old (the limit is " + std::to_string(max_stale) + "): pull again"; }
      const float scale = ((float)members / n_) * stale_weight(stale, alpha_);
      for (auto& [n, dv] : d) outer_apply(w_(n), v_[n].data(), dv.data(), dv.size(), scale, lr_, mom_);
      version_++; arrivals_++; tokens_ += tokens; plan.credit(part, tokens); credit_who(on_earn, peer, attr, tokens, stale_weight(stale, alpha_));
      char buf[200]; snprintf(buf, sizeof buf, "arrival %ld from %.16s (part %s): base %ld, stale %ld, weight %.4f, %.0f tokens -> version %ld", arrivals_, peer.c_str(), part.c_str(), base, stale, scale, tokens, version_); log(buf);
      if (!delta_dir.empty()) { std::ofstream f(delta_dir + "/delta-" + std::to_string(arrivals_) + "-" + std::to_string(base) + "-" + fmt + ".bin", std::ios::binary); f.write(payload.data(), (std::streamsize)payload.size()); }
      return "OK " + std::to_string(version_) + " " + std::to_string(stale) + " " + std::to_string(scale);
    }
    return "ERR unknown island request";
  }
 private:
  Config c_; Getter w_; float n_, lr_, mom_, alpha_; std::string tok_; Tensors v_; std::mutex mu_; long version_ = 0, arrivals_ = 0; double tokens_ = 0;
};
template <class H> inline void serve_connection(H& co, int fd) {
  net::Conn c(fd); net::set_timeout(fd, 600000); if (!net::accept_kind(c)) return; std::string line, pl, out;
  while (net::recv_msg(c, line, pl)) { const std::string r = co.handle(line, pl, c.peer, out); if (!net::send_msg(c, r, out)) break; }
}
template <class H> inline void run_server(H& co, int listen_fd, std::atomic<bool>& stop) {
  while (!stop) { pollfd p{}; p.fd = listen_fd; p.events = POLLIN; if (sock::poll(&p, 1, 200) <= 0) continue; const int fd = accept(listen_fd, nullptr, nullptr); if (fd < 0) continue; std::thread([&co, fd] { try { serve_connection(co, fd); } catch (std::exception&) {} }).detach(); }
}

// Re-apply the arrivals a coordinator kept (`--keep-deltas DIR`: delta-<arrival>-<base>-<f32|q8>.bin, one per accepted arrival, in order) to the weights it started from: the same outer steps in the same order give the
// same bits (the staleness of arrival A on base B is (A - 1) - B, since every accepted arrival is one outer step). Returns the arrivals applied.
inline long replay_arrivals(Coordinator& co, const std::string& dir, std::string& err) {
  namespace fs = std::filesystem; std::map<long, std::pair<long, std::string>> by_arrival;   // arrival -> (base, format)
  std::error_code ec; for (auto& e : fs::directory_iterator(dir, ec)) { const std::string n = e.path().filename().string(); long a = 0, b = 0; char f[8] = {0}; if (sscanf(n.c_str(), "delta-%ld-%ld-%3[a-z0-9].bin", &a, &b, f) == 3) by_arrival[a] = {b, f}; }
  if (by_arrival.empty()) { err = "no delta-*.bin files in " + dir; return 0; }
  const bool was = co.allow_any, was8 = co.allow_q8; co.allow_any = true; co.allow_q8 = true; long applied = 0;
  for (auto& [a, bf] : by_arrival) {
    if (a != co.version() + 1) { err = "arrival " + std::to_string(a) + " follows version " + std::to_string(co.version()) + ": the log has a gap"; break; }
    std::ifstream f(dir + "/delta-" + std::to_string(a) + "-" + std::to_string(bf.first) + "-" + bf.second + ".bin", std::ios::binary); std::string pl((std::istreambuf_iterator<char>(f)), {}), out;
    const std::string r = co.handle("ISLAND PUSH " + std::to_string(bf.first) + " " + bf.second + " 0", pl, "replay", out); if (r.rfind("OK", 0) != 0) { err = "arrival " + std::to_string(a) + ": " + r; break; } applied++;
  }
  co.allow_any = was; co.allow_q8 = was8; return applied;
}

// ---- the front of the outer step at the shard holders ---------------------------------------------------------------------------------------------------------------------------------------------------
// The same protocol as the Coordinator (an island does not know the difference), but this process keeps no model and no momentum: an arrival is queued and handed, in order, to the trainer in outer mode
// (src/dtrain.hpp), which splits it by shard and has the holders apply it. A PULL is answered from the model the swarm serves (its last snapshot: `pull` reads it), and says which step that is; an arrival's
// staleness is the number of outer steps since that step. Arrivals that were applied are kept like the Coordinator keeps them (`--keep-deltas`; numbered from the first one of this run), so `islands replay` reproduces the run.
class HolderFront : public OuterFeed {
 public:
  HolderFront(Config c, std::string tokenizer, std::function<bool(std::string&)> pull) : c_(c), tok_(std::move(tokenizer)), pull_(std::move(pull)) {}
  std::set<std::string> allow; bool allow_any = false, allow_web = false, allow_q8 = false;   /* allow_q8: only to replay old kept arrivals */ std::function<void(const std::string&)> log = [](const std::string&) {}; std::string delta_dir; long max_arrivals = 0; std::function<void()> on_done; int timeout_s = 900;
  // BATCHING (many helpers, e.g. browsers): arrivals that come within window_s of each other (or until `expect()` helpers have all sent theirs) are combined into ONE outer step: their pseudo-gradients, each weighted by its
  // staleness, are averaged over max(batch, expect()) - the number of helpers that share a round - so that ten helpers move the model by their mean and not ten times as far, and the holders commit once, not ten times.
  std::function<void(const std::string& who, double tokens)> on_earn;   // TOKEN ACCOUNTS: told of every update that was integrated, with the tokens it trained (weighted by how old it was)
  WorkPlan plan;   // which part (expert) the next island is asked to train
  double window_s = 0; size_t max_batch = 64; float alpha = 0.5f; long max_stale = 0; std::function<int()> expect;
  long arrivals() { std::lock_guard<std::mutex> lk(mu_); return arrivals_; }
  double tokens() { std::lock_guard<std::mutex> lk(mu_); return tokens_; }
  long version() { std::lock_guard<std::mutex> lk(mu_); return committed_; }
  const Config& config() const { return c_; }
  // The coordinator is ending (the trainer has stopped): every arrival still waiting gets an answer, new ones are refused, and this waits (briefly) until no connection is inside handle() any more - the connection
  // threads are detached and hold a reference to this object.
  void shutdown() {
    std::unique_lock<std::mutex> lk(mu_); stopping_ = true; const std::string why = "ERR stopping: the coordinator is ending; push to the next one";
    for (auto& p : q_) { p->reply = why; p->done = true; } q_.clear(); if (cur_) { cur_->reply = why; cur_->done = true; cur_.reset(); } for (auto& p : curv_) { p->reply = why; p->done = true; } curv_.clear();
    cv_.notify_all(); cv_.wait_for(lk, std::chrono::seconds(15), [&] { return active_ == 0; });
  }
  // The trainer in outer mode is not running (it has not started yet, or has ended for lack of helpers): PULL and PUSH are answered "try again" instead of being queued, and what is queued is answered now.
  void set_open(bool open, const std::string& why = "ERR the trainer is not running: try again in a moment") {
    std::unique_lock<std::mutex> lk(mu_); open_ = open; if (open) return;
    for (auto& p : q_) { p->reply = why; p->done = true; } q_.clear(); if (cur_) { cur_->reply = why; cur_->done = true; cur_.reset(); } for (auto& p : curv_) { p->reply = why; p->done = true; } curv_.clear(); cv_.notify_all();
  }
  std::string handle(const std::string& line, const std::string& payload, const std::string& peer, std::string& out) {
    { std::lock_guard<std::mutex> lk(mu_); if (stopping_) { out.clear(); return "ERR stopping: the coordinator is ending; push to the next one"; } active_++; }
    struct Guard { HolderFront* f; ~Guard() { std::lock_guard<std::mutex> lk(f->mu_); f->active_--; f->cv_.notify_all(); } } guard{this};
    return handle_(line, payload, peer, out);
  }
 private:
  std::string handle_(const std::string& line, const std::string& payload, const std::string& peer, std::string& out) {
    out.clear(); std::istringstream is(line); std::string a, cmd; is >> a >> cmd; if (a != "ISLAND") return "ERR not an island request";
    if (!allow_any && !(allow_web && peer.rfind("web:", 0) == 0) && !(peer.size() == 64 && allow.count(peer))) { log("refused " + (peer.empty() ? std::string("an unsecured connection") : "the key " + peer) + " (the owner allows it with --allow " + (peer.empty() ? "KEY" : peer) + ")"); return peer.empty() ? "ERR not allowed: this connection is not secured, so there is no key to check (between two machines it always is; on ONE machine set SYNCZERO_SECURE=always on both sides)" : "ERR not allowed: your key is '" + peer + "'; the owner adds it with --allow " + peer; }
    if (cmd == "HELLO") { std::string id; is >> id; std::lock_guard<std::mutex> lk(mu_); out = tok_; log("island " + id + " (" + peer.substr(0, 16) + ") joined; the model it will pull is at step " + std::to_string(snap_));
      return "OK " + std::to_string(c_.vocab) + " " + std::to_string(c_.d) + " " + std::to_string(c_.layers) + " " + std::to_string(c_.heads) + " " + std::to_string(c_.ctx) + " " + ffs(c_) + " " + std::to_string(snap_); }
    if ((cmd == "PULL" || cmd == "PUSH") && !open_) return "ERR the trainer is not running: try again in a moment";
    if (cmd == "PULL") {
      std::lock_guard<std::mutex> lk(mu_); if (!have_snap_) return "ERR the trainer has not started yet: try again";
      if (cache_ver_ != snap_ || cache_.empty()) { std::string w; if (!pull_(w)) return "ERR cannot read the model from the swarm"; cache_.swap(w); cache_ver_ = snap_; }
      out = cache_; long unit = 0; const std::string part = plan.assign(unit); return "OK " + std::to_string(cache_ver_) + " " + part + " " + std::to_string(unit);
    }
    if (cmd == "PUSH") {
      auto p = std::make_shared<Pending>(); is >> p->a.base >> p->a.fmt >> p->a.tokens >> p->a.members >> p->a.part >> p->a.attr; if (p->a.members < 1) p->a.members = 1; if (!valid_part(c_, p->a.part)) return "ERR unknown part: " + p->a.part; p->a.payload = payload; p->a.peer = peer;
      if (p->a.fmt != "f32" && !(p->a.fmt == "q8" && allow_q8)) return "ERR format: float32 only - training is float32 everywhere, int8 is for inference only";
      { Tensors d; if (!decode_delta(c_, payload, p->a.fmt == "q8", d, p->a.part)) return "ERR the pseudo-gradient has the wrong size for this model"; }
      std::unique_lock<std::mutex> lk(mu_); q_.push_back(p); cv_.notify_all();
      if (!cv_.wait_for(lk, std::chrono::seconds(timeout_s), [&] { return p->done || stopping_; })) return "ERR timeout: the swarm did not apply the arrival in time";
      return p->done ? p->reply : std::string("ERR stopping: the coordinator is ending; push to the next one");
    }
    return "ERR unknown island request";
  }
 public:
  // OuterFeed (the trainer's side)
  bool next(OuterArrival& a, int wait_ms) override {
    std::unique_lock<std::mutex> lk(mu_); if (!cv_.wait_for(lk, std::chrono::milliseconds(wait_ms), [&] { return !q_.empty(); })) return false;
    if (window_s <= 0) { cur_ = q_.front(); q_.pop_front(); a = cur_->a; return true; }
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds((long)(window_s * 1000));   // (collect: until the window is over, or everybody who is helping has sent theirs)
    cv_.wait_until(lk, until, [&] { return stopping_ || q_.size() >= std::min(max_batch, (size_t)std::max(1, expect ? expect() : 1)); });
    std::vector<std::shared_ptr<Pending>> take; while (!q_.empty() && take.size() < max_batch) { take.push_back(q_.front()); q_.pop_front(); }
    const long cur = committed_; std::vector<std::shared_ptr<Pending>> keep; std::vector<float> sw;
    for (auto& p : take) {
      const long stale = cur - p->a.base;
      if (p->a.base < 0 || p->a.base > cur) { p->reply = "ERR stale: unknown base version"; p->done = true; log("an arrival from " + p->a.peer.substr(0, 16) + " refused: its base " + std::to_string(p->a.base) + " is not a version of this run (now " + std::to_string(cur) + ")"); continue; }
      if (max_stale > 0 && stale > max_stale) { p->reply = "ERR stale: your weights are " + std::to_string(stale) + " outer steps old (the limit is " + std::to_string(max_stale) + "): pull again"; p->done = true; continue; }
      p->stale = stale; p->w = stale_weight(stale, alpha); p->sw0 = p->w; keep.push_back(p); sw.push_back(p->w); plan.credit(p->a.part, p->a.tokens);
    }
    cv_.notify_all(); if (keep.empty()) return false;
    double U = 0; for (auto& p : keep) U += (double)p->a.members;   // helpers behind these arrivals (an aggregator's arrival counts for all of its members)
    const float N = (float)std::max(U, (double)std::max(1, expect ? expect() : 1)); Tensors sum; std::map<std::string, double> cover; double tok = 0;
    double mean_tok = 0; for (auto& p : keep) mean_tok += p->a.tokens; mean_tok = keep.empty() ? 1 : std::max(1.0, mean_tok / U);   // tokens per helper
    for (auto& sp : model_specs(c_)) sum[sp.name].assign(spec_numel(sp), 0.f);
    for (size_t i = 0; i < keep.size(); i++) {
      Tensors d; if (!decode_delta(c_, keep[i]->a.payload, keep[i]->a.fmt == "q8", d, keep[i]->a.part)) { keep[i]->reply = "ERR the pseudo-gradient has the wrong size"; keep[i]->done = true; keep[i] = nullptr; continue; }
      const float f = sw[i] * (float)keep[i]->a.members * (float)(std::max(1.0, keep[i]->a.tokens / (double)keep[i]->a.members) / mean_tok);   // (divided below: by the helpers that cover each tensor)
      for (auto& kv : d) { auto& v = sum[kv.first]; for (size_t k = 0; k < v.size(); k++) v[k] += f * kv.second[k]; cover[kv.first] += (double)keep[i]->a.members; } tok += keep[i]->a.tokens; keep[i]->w = f / N;
    }
    for (auto& kv : sum) { const double cv = cover[kv.first]; if (cv <= 0) continue; const float den = cv >= U ? N : (float)cv; for (auto& x : kv.second) x /= den; }   // (a tensor only some helpers train - an expert - is the mean of those)
    curv_.clear(); for (auto& p : keep) if (p) curv_.push_back(p); if (curv_.empty()) return false;
    std::string pl; for (auto& s : model_specs(c_)) pl.append((const char*)sum.at(s.name).data(), sum.at(s.name).size() * 4);
    a = OuterArrival(); a.payload = std::move(pl); a.fmt = "f32"; a.part = "all"; a.base = cur; a.tokens = tok; a.weighted = true; a.peer = curv_.size() == 1 ? curv_[0]->a.peer : std::to_string(curv_.size()) + " helpers"; return true;
  }
  void applied(const OuterArrival& a, long version, long stale, float scale) override {
    if (!a.weighted) plan.credit(a.part, a.tokens);
    if (on_earn) { if (a.weighted) { for (auto& p : curv_) credit_who(on_earn, p->a.peer, p->a.attr, p->a.tokens, p->sw0); } else credit_who(on_earn, a.peer, a.attr, a.tokens, stale_weight(stale, alpha)); }
    std::lock_guard<std::mutex> lk(mu_); committed_ = version; const long members = curv_.empty() ? 1 : (long)curv_.size(); arrivals_ += members; tokens_ += a.tokens;
    char buf[200]; if (a.weighted) snprintf(buf, sizeof buf, "batch of %ld arrival(s) from %.16s (arrivals so far %ld): %.0f tokens -> version %ld", members, a.peer.c_str(), arrivals_, a.tokens, version); else snprintf(buf, sizeof buf, "arrival %ld from %.16s: base %ld, stale %ld, weight %.4f, %.0f tokens -> version %ld", arrivals_, a.peer.c_str(), a.base, stale, (double)scale, a.tokens, version); log(buf);
    if (!delta_dir.empty() && !a.weighted) { std::ofstream f(delta_dir + "/delta-" + std::to_string(arrivals_) + "-" + std::to_string(a.base - start_) + "-" + a.fmt + ".bin", std::ios::binary); f.write(a.payload.data(), (std::streamsize)a.payload.size()); }
    finish(std::string("OK ") + std::to_string(version) + " " + std::to_string(stale) + " " + std::to_string(scale));
    if (max_arrivals > 0 && arrivals_ >= max_arrivals && on_done) on_done();
  }
  void refused(const OuterArrival& a, const std::string& why) override { std::lock_guard<std::mutex> lk(mu_); log("arrival from " + a.peer.substr(0, 16) + " refused: " + why); finish("ERR stale: " + why); }
  void failed(const OuterArrival& a, const std::string& why) override { std::lock_guard<std::mutex> lk(mu_); log("arrival from " + a.peer.substr(0, 16) + " not applied: " + why); finish("ERR not applied: " + why); }
  void snapshot(long step) override { std::lock_guard<std::mutex> lk(mu_); if (!have_snap_) { start_ = step; committed_ = step; have_snap_ = true; } snap_ = step; if (step > committed_) committed_ = step; }   // (a later run of the trainer, after the swarm trained by itself in between, starts at a higher step)
 private:
  struct Pending { OuterArrival a; bool done = false; std::string reply; long stale = 0; float w = 1.f, sw0 = 1.f; };
  void finish(const std::string& r) {
    if (cur_) { cur_->reply = r; cur_->done = true; cur_.reset(); }
    for (auto& p : curv_) { p->reply = r.rfind("OK ", 0) == 0 ? "OK " + std::to_string(committed_) + " " + std::to_string(p->stale) + " " + std::to_string(p->w) : r; p->done = true; } curv_.clear(); cv_.notify_all();
  }
  Config c_; std::string tok_; std::function<bool(std::string&)> pull_; std::mutex mu_; std::condition_variable cv_; std::deque<std::shared_ptr<Pending>> q_; std::shared_ptr<Pending> cur_; std::vector<std::shared_ptr<Pending>> curv_;
  std::string cache_; long cache_ver_ = -1, snap_ = 0, start_ = 0, committed_ = 0, arrivals_ = 0; bool have_snap_ = false, stopping_ = false, open_ = true; int active_ = 0; double tokens_ = 0;
};

// ---- an island ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
struct IslandOpts {
  std::string host = "127.0.0.1", id = "island", data, coordinator_key; std::function<std::string(const std::string&)> text_fn; /* other text for the part this round trains (the chunks that go to that expert) */ double round_seconds = 0; /* > 0: a round is a time budget, not a number of steps */ int port = 7200, local_steps = 25, rounds = 0 /* 0: until stopped */, batch = 4, delay_ms = 0, io_ms = 600000; float lr = 3e-3f; bool q8 = false;   /* never on its own: updates are float32 (int8 is for inference only) */
  std::function<void(const std::string&)> say = [](const std::string&) {}; const std::atomic<bool>* stop = nullptr;
};
// Trains until `rounds` are done (or stop). Returns the number of rounds pushed, -1 on a failure to reach the coordinator.
inline int run_island(const IslandOpts& o) {
  auto call = [&](const std::string& line, const std::string* pl) { return net::rpc(o.host, o.port, line, pl, 3000, o.io_ms, o.coordinator_key); };
  net::Reply h = call("ISLAND HELLO " + o.id, nullptr); if (!h.ok || h.line.rfind("OK", 0) != 0) { o.say("cannot join the coordinator: " + (h.line.empty() ? std::string("no answer") : h.line)); return -1; }
  const std::string text = o.text_fn && o.data.empty() ? o.text_fn("all") : load_corpus(o.data); IslandCore core; std::string err; std::string text_part = "all";
  { std::istringstream is(h.line.substr(2)); std::string shape, w; for (int i = 0; i < 6 && (is >> w); i++) shape += (i ? " " : "") + w;   // "vocab d layers heads ctx ff", then the version
    if (!core.init(shape, h.payload, text, o.id, err)) { o.say(err == "too little text to train on" ? "--data has too little text" : err); return -1; } }
  const Config& c = core.c; int done = 0;
  for (; (o.rounds <= 0 || done < o.rounds) && !(o.stop && o.stop->load()); done++) {
    net::Reply p = call("ISLAND PULL", nullptr); if (!p.ok || p.line.rfind("OK", 0) != 0) { o.say("pull failed: " + p.line); return done; }
    const long ver = atol(p.line.c_str() + 3); std::string part = "all"; long unit = 0; { std::istringstream ps(p.line.substr(3)); long vv; ps >> vv >> part >> unit; if (part.empty()) part = "all"; }   // (the reply says which part of the model to train and which work unit this is)
    if (!core.set_weights(p.payload)) { o.say("the weights have the wrong size"); return done; } core.set_work(part, unit); if (o.text_fn && part != text_part) { const std::string t2 = o.text_fn(part); if (!t2.empty() && core.set_text(t2)) { text_part = part; o.say("training text for part " + part + ": " + std::to_string(t2.size() / 1024) + " KB of the chunks that go to it"); } }
    int done_steps = o.local_steps; const float loss = o.round_seconds > 0 ? core.train_for(o.round_seconds, o.batch, o.lr, done_steps) : core.train(o.local_steps, o.batch, o.lr);
    if (o.delay_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(o.delay_ms));   // (a slow island, or a slow link)
    const std::string d = core.delta(o.q8);
    net::Reply r = call("ISLAND PUSH " + std::to_string(ver) + " " + (o.q8 ? "q8" : "f32") + " " + std::to_string((long)done_steps * o.batch * c.ctx) + " 1 " + core.part(), &d);
    if (r.line.rfind("ERR stale", 0) == 0) { o.say("round " + std::to_string(done + 1) + ": the coordinator refused it as too old (" + r.line.substr(4, 60) + "); pulling again"); continue; }
    // (an ERR answer comes back as not ok, so a refusal as too old is recognised by its text, not by r.ok)
    if (!r.ok || r.line.rfind("OK", 0) != 0) { o.say("push failed: " + r.line); return done; }
    o.say("round " + std::to_string(done + 1) + ": trained " + std::to_string(done_steps) + " steps from version " + std::to_string(ver) + " (loss " + std::to_string(loss).substr(0, 5) + "), pushed " + std::to_string(d.size() / 1024) + " KB -> " + r.line.substr(3));
  }
  return done;
}

}  // namespace swarm::islands
