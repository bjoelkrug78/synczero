// An AGGREGATOR: a node of the tree between the helpers and the swarm. Downstream it is an island coordinator (the same protocol, so native islands and the browser door connect to it unchanged); upstream it is ONE island.
// Everything is float32. Two ways of working:
//  * IMMEDIATE (default): the updates that arrive within a window are combined into ONE update per part (the weighted mean: each update by how old its base is and by the tokens it trained) and pushed upstream, with
//    the number of helpers behind it (ISLAND PUSH <base> f32 <tokens> <members> <part>); the members wait for the answer.
//  * DEFERRED (`defer`): for blocks of minutes to hours. An update is added to a running weighted sum at once (the aggregator holds ONE model per part, however many helpers there are), the helper is answered "queued",
//    and the sum is pushed upstream when the MERGE WINDOW opens (a stretch of the local night, e.g. 01:00 to 05:00 in this aggregator's time zone) - or when merge_now() is called. The sum is saved to `spool` now and then, so
//    a restart does not lose a day's work. This is the day / night cycle of docs/DAYNIGHT.md: the day collects, the night merges and hands the result up.
// A PART is "all", "base" or an expert "e<J>" (island_core.hpp): the updates of different parts do not overlap, so each part is combined on its own. The aggregator hands the parts out in turn (WorkPlan) with the model.
#pragma once
#include <ctime>
#include "islands.hpp"

namespace swarm::islands {

class Aggregator {
 public:
  using Upstream = std::function<std::string(const std::string& line, const std::string& payload, std::string& out)>;   // the reply line ("OK ..." / "ERR ..."); `out`: its payload
  Aggregator(Upstream up, double window_s = 5, size_t max_batch = 256) : up_(std::move(up)), window_s_(window_s), max_batch_(max_batch) {}
  ~Aggregator() { stop(); }
  std::set<std::string> allow; bool allow_any = false, allow_web = false; std::function<void(const std::string&)> log = [](const std::string&) {};
  std::function<int()> expect; float alpha = 0.5f; long max_stale = 0; double refresh_s = 20; WorkPlan plan;
  // deferred mode
  bool defer = false; std::string spool; double ckpt_s = 300, merge_gap_s = 3600; int merge_from_min = -1, merge_to_min = -1, tz_offset_min = 0;   // merge window in local minutes of the day (-1: none: every merge_gap_s)
  std::function<long long()> now_unix = [] { return (long long)std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count(); };
  bool in_merge_window(long long utc_s) const {
    if (merge_from_min < 0 || merge_to_min < 0) return true; long long m = (utc_s / 60 + tz_offset_min) % 1440; if (m < 0) m += 1440;
    return merge_from_min <= merge_to_min ? (m >= merge_from_min && m < merge_to_min) : (m >= merge_from_min || m < merge_to_min);
  }
  bool start(std::string& err) {
    std::string out; const std::string r = up_("ISLAND HELLO aggregator", "", out); if (r.rfind("OK", 0) != 0) { err = "the upstream said: " + r; return false; }
    { std::istringstream is(r.substr(2)); is >> c_.vocab >> c_.d >> c_.layers >> c_.heads >> c_.ctx >> FfTok{c_}; if (!is) { err = "cannot read the upstream's model shape"; return false; } is >> top_; }
    tok_ = out; if (!pull_locked(err)) return false; if (defer && !spool.empty()) { std::error_code ec; std::filesystem::create_directories(spool, ec); load_spool(); }
    run_ = true; th_ = std::thread([this] { loop(); }); return true;
  }
  void stop() { { std::lock_guard<std::mutex> lk(mu_); if (!run_) return; run_ = false; for (auto& p : q_) { p->reply = "ERR stopping: push to the next one"; p->done = true; } q_.clear(); if (defer) save_spool(); } cv_.notify_all(); if (th_.joinable()) th_.join(); }
  const Config& config() const { return c_; }
  long version() { std::lock_guard<std::mutex> lk(mu_); return top_; }
  long arrivals() { std::lock_guard<std::mutex> lk(mu_); return arrivals_; }
  double tokens() { std::lock_guard<std::mutex> lk(mu_); return tokens_; }
  long pushes_upstream() { std::lock_guard<std::mutex> lk(mu_); return pushes_; }
  long pending_updates() { std::lock_guard<std::mutex> lk(mu_); long n = 0; for (auto& kv : acc_) n += kv.second.count; return n; }   // deferred: updates waiting for the merge
  // Push every part's running sum upstream now (what the night does). Returns the number of parts that were accepted; the others stay.
  int merge_now() {
    std::vector<std::string> parts; { std::lock_guard<std::mutex> lk(mu_); for (auto& kv : acc_) if (kv.second.count > 0) parts.push_back(kv.first); } int ok = 0;
    for (auto& part : parts) {
      std::string pl, line, attr; long count = 0; double tok = 0; long members = 0; long L;
      { std::lock_guard<std::mutex> lk(mu_); std::string e; pull_locked(e); Acc& a = acc_[part]; if (a.count == 0) continue; L = top_; tok = a.tok; members = a.members; count = a.count; attr = make_attr(a.who); const double den = std::max(1.0, a.tok);
        for (auto& sp : model_specs(c_)) if (part_has(part, sp.name)) { const auto& v = a.S.at(sp.name); std::vector<float> m(v.size()); for (size_t k = 0; k < v.size(); k++) m[k] = (float)((double)v[k] / den); pl.append((const char*)m.data(), m.size() * 4); } }
      std::string out; const std::string r = up_("ISLAND PUSH " + std::to_string(L) + " f32 " + std::to_string((long)tok) + " " + std::to_string(members) + " " + part + (attr.empty() ? "" : " " + attr), pl, out);
      std::lock_guard<std::mutex> lk(mu_); pushes_++;
      if (r.rfind("OK", 0) == 0) { std::istringstream is(r.substr(2)); long ver = 0; is >> ver; top_ = std::max(top_, ver); arrivals_ += count; tokens_ += tok; acc_.erase(part); last_merge_ = steady(); cache_at_ = -1e9; ok++;
        char b[220]; snprintf(b, sizeof b, "merged %ld update(s) of part %s (%ld helpers, %.0f tokens) into one -> version %ld", count, part.c_str(), members, tok, ver); log(b); save_spool(); }
      else log("the upstream refused the merged update of part " + part + ": " + r.substr(0, 100));
    }
    return ok;
  }
  std::string handle(const std::string& line, const std::string& payload, const std::string& peer, std::string& out) {
    out.clear(); std::istringstream is(line); std::string a, cmd; is >> a >> cmd; if (a != "ISLAND") return "ERR not an island request";
    if (!allow_any && !(allow_web && peer.rfind("web:", 0) == 0) && !(peer.size() == 64 && allow.count(peer))) { log("refused " + (peer.empty() ? std::string("an unsecured connection") : "the key " + peer)); return "ERR not allowed"; }
    if (cmd == "HELLO") { std::lock_guard<std::mutex> lk(mu_); out = tok_; return "OK " + std::to_string(c_.vocab) + " " + std::to_string(c_.d) + " " + std::to_string(c_.layers) + " " + std::to_string(c_.heads) + " " + std::to_string(c_.ctx) + " " + ffs(c_) + " " + std::to_string(cache_ver_); }
    if (cmd == "PULL") {
      std::lock_guard<std::mutex> lk(mu_); if (steady() - cache_at_ > refresh_s) { std::string e; pull_locked(e); }
      if (cache_.empty()) return "ERR the upstream's model is not available yet: try again"; out = cache_; long unit = 0; const std::string part = plan.assign(unit); return "OK " + std::to_string(cache_ver_) + " " + part + " " + std::to_string(unit);
    }
    if (cmd == "PUSH") {
      auto p = std::make_shared<Pending>(); std::string fmt; is >> p->base >> fmt >> p->tokens >> p->members >> p->part >> p->attr; p->who = peer; if (p->members < 1) p->members = 1; if (p->part.empty()) p->part = "all";
      if (fmt != "f32") return "ERR format: float32 only - training is float32 everywhere, int8 is for inference only";
      if (!valid_part(c_, p->part)) return "ERR unknown part: " + p->part;
      Tensors d; if (!decode_delta(c_, payload, false, d, p->part)) return "ERR the pseudo-gradient has the wrong size for this model";
      if (defer) {
        std::lock_guard<std::mutex> lk(mu_); const long stale = top_ - p->base;
        if (p->base < 0 || p->base > top_) return "ERR stale: unknown base version";
        if (max_stale > 0 && stale > max_stale) return "ERR stale: your weights are " + std::to_string(stale) + " versions old (the limit is " + std::to_string(max_stale) + "): pull again";
        const float w = stale_weight(stale, alpha) * (float)std::max(1.0, p->tokens); Acc& ac = acc_[p->part];   // (the sum of w * delta; its weight is the tokens: dividing by the tokens at the merge gives the weighted mean)
        for (auto& sp : model_specs(c_)) if (part_has(p->part, sp.name)) { auto& S = ac.S[sp.name]; if (S.empty()) S.assign(spec_numel(sp), 0.f); const auto& dv = d.at(sp.name); for (size_t k = 0; k < S.size(); k++) S[k] += w * dv[k]; }
        add_who(ac.who, p->who, p->attr, p->tokens); ac.tok += std::max(1.0, p->tokens); ac.members += p->members; ac.count++; plan.credit(p->part, p->tokens); dirty_ = true; long n = 0; for (auto& kv : acc_) n += kv.second.count;
        return "OK queued " + std::to_string(n) + " " + std::to_string(top_);
      }
      p->payload = payload; std::unique_lock<std::mutex> lk(mu_); if (!run_) return "ERR stopping: push to the next one"; q_.push_back(p); cv_.notify_all();
      if (!cv_.wait_for(lk, std::chrono::seconds(900), [&] { return p->done; })) return "ERR timeout: the swarm did not answer in time"; return p->reply;
    }
    return "ERR unknown island request";
  }
 private:
  static void add_who(std::map<std::string, double>& m, const std::string& peer, const std::string& attr, double tokens) {   // the work behind an arrival: whoever the pusher names (an aggregator below us), else the pusher
    if (!attr.empty() && peer.rfind("web:", 0) != 0) { const auto r = parse_attr(attr, tokens); if (!r.empty()) { for (auto& x : r) m[x.first] += x.second; return; } }
    if (attr_who_ok(peer)) m[peer] += tokens; }
  struct Pending { std::string who, attr, payload, reply, part = "all"; long base = 0, members = 1; double tokens = 0; bool done = false; long stale = 0; float w = 1.f; };
  struct Acc { std::map<std::string, double> who; Tensors S; double tok = 0; long members = 0, count = 0; };
  static double steady() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
  bool pull_locked(std::string& err) {   // (mu_ held, or before the thread starts) the upstream's model, and which version it is
    std::string out; const std::string r = up_("ISLAND PULL", "", out); if (r.rfind("OK", 0) != 0) { err = "the upstream said: " + r; return false; }
    cache_.swap(out); cache_ver_ = atol(r.c_str() + 3); cache_at_ = steady(); top_ = std::max(top_, cache_ver_); return true;
  }
  // the running sums on disk: "PART name tok members count" + the part's tensors (float32, spec order); written to a temporary file and renamed
  void save_spool() {
    if (spool.empty() || !defer) return; const std::string tmp = spool + "/acc.tmp"; { std::ofstream f(tmp, std::ios::binary); if (!f) return;
      for (auto& kv : acc_) { if (kv.second.count == 0) continue; f << "PART " << kv.first << ' ' << (long long)kv.second.tok << ' ' << kv.second.members << ' ' << kv.second.count << '\n';
        for (auto& sp : model_specs(c_)) if (part_has(kv.first, sp.name)) f.write((const char*)kv.second.S.at(sp.name).data(), (std::streamsize)(spec_numel(sp) * 4)); } }
    std::error_code ec; std::filesystem::rename(tmp, spool + "/acc.bin", ec); dirty_ = false; last_ckpt_ = steady();
  }
  void load_spool() {
    std::ifstream f(spool + "/acc.bin", std::ios::binary); if (!f) return; std::string tag, part; long long tok = 0; long members = 0, count = 0; long loaded = 0;
    while (f >> tag >> part >> tok >> members >> count) { f.get(); if (tag != "PART" || !valid_part(c_, part)) break; Acc a; a.tok = (double)tok; a.members = members; a.count = count;
      for (auto& sp : model_specs(c_)) if (part_has(part, sp.name)) { auto& v = a.S[sp.name]; v.resize(spec_numel(sp)); f.read((char*)v.data(), (std::streamsize)(v.size() * 4)); } if (!f) break; acc_[part] = std::move(a); loaded += count; }
    if (loaded) log("restored " + std::to_string(loaded) + " update(s) from " + spool + ": they are merged at the next merge window");
  }
  void loop() {
    std::unique_lock<std::mutex> lk(mu_);
    while (run_) {
      if (defer) {   // the day collects (PUSH does the work); this thread saves now and then and, when the window is open, merges
        cv_.wait_for(lk, std::chrono::seconds(1), [&] { return !run_; }); if (!run_) break;
        if (dirty_ && steady() - last_ckpt_ > ckpt_s) save_spool();
        bool any = false; for (auto& kv : acc_) any |= kv.second.count > 0;
        if (any && in_merge_window(now_unix()) && steady() - last_merge_ > merge_gap_s) { lk.unlock(); merge_now(); lk.lock(); last_merge_ = steady(); }
        continue;
      }
      cv_.wait(lk, [&] { return !run_ || !q_.empty(); }); if (!run_) break;
      const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds((long)(window_s_ * 1000));
      cv_.wait_until(lk, until, [&] { return !run_ || q_.size() >= std::min(max_batch_, (size_t)std::max(1, expect ? expect() : 1)); }); if (!run_) break;
      std::vector<std::shared_ptr<Pending>> take; while (!q_.empty() && take.size() < max_batch_) { take.push_back(q_.front()); q_.pop_front(); }
      const long L = top_; std::map<std::string, std::vector<std::shared_ptr<Pending>>> by_part;
      for (auto& p : take) {
        const long stale = L - p->base;
        if (p->base < 0 || p->base > L) { p->reply = "ERR stale: unknown base version"; p->done = true; continue; }
        if (max_stale > 0 && stale > max_stale) { p->reply = "ERR stale: your weights are " + std::to_string(stale) + " versions old (the limit is " + std::to_string(max_stale) + "): pull again"; p->done = true; continue; }
        p->stale = stale; p->w = stale_weight(stale, alpha); by_part[p->part].push_back(p); plan.credit(p->part, p->tokens);
      }
      cv_.notify_all();
      for (auto& [part, keep] : by_part) {   // one combined update per part
        double U = 0, tok = 0; for (auto& p : keep) { U += (double)p->members; tok += p->tokens; } const double mean_tok = std::max(1.0, tok / U);
        Tensors sum; bool first = true; std::vector<std::shared_ptr<Pending>> used;
        for (auto& p : keep) {
          Tensors d; if (!decode_delta(c_, p->payload, false, d, part)) { p->reply = "ERR the pseudo-gradient has the wrong size"; p->done = true; continue; }
          const float f = p->w * (float)p->members * (float)(std::max(1.0, p->tokens / (double)p->members) / mean_tok) / (float)U;
          if (first) { for (auto& kv : d) sum[kv.first].assign(kv.second.size(), 0.f); first = false; }
          for (auto& kv : d) { auto& v = sum[kv.first]; for (size_t k = 0; k < v.size(); k++) v[k] += f * kv.second[k]; } p->w = f; used.push_back(p);
        }
        if (used.empty()) { cv_.notify_all(); continue; }
        std::string pl; for (auto& sp : model_specs(c_)) if (part_has(part, sp.name)) pl.append((const char*)sum.at(sp.name).data(), sum.at(sp.name).size() * 4);
        long Uc = 0; std::map<std::string, double> wm; for (auto& p : used) { Uc += p->members; add_who(wm, p->who, p->attr, p->tokens); } const std::string attr = make_attr(wm);
        lk.unlock(); std::string out; const std::string r = up_("ISLAND PUSH " + std::to_string(L) + " f32 " + std::to_string((long)tok) + " " + std::to_string(Uc) + " " + part + (attr.empty() ? "" : " " + attr), pl, out); lk.lock();
        pushes_++;
        if (r.rfind("OK", 0) == 0) { std::istringstream is(r.substr(2)); long ver = 0; is >> ver; top_ = std::max(top_, ver); arrivals_ += (long)used.size(); tokens_ += tok;
          for (auto& p : used) p->reply = "OK " + std::to_string(top_) + " " + std::to_string(p->stale) + " " + std::to_string(p->w);
          char b[200]; snprintf(b, sizeof b, "combined %zu arrival(s) of part %s (%ld helpers, %.0f tokens) into one update -> version %ld", used.size(), part.c_str(), Uc, tok, ver); log(b); cache_at_ = -1e9;
        } else { for (auto& p : used) p->reply = r; log("the upstream refused the combined update: " + r.substr(0, 100)); cache_at_ = -1e9; }
        for (auto& p : used) p->done = true; cv_.notify_all();
      }
    }
  }
  Upstream up_; double window_s_; size_t max_batch_; Config c_; std::string tok_, cache_; long cache_ver_ = 0, top_ = 0, arrivals_ = 0, pushes_ = 0; double tokens_ = 0, cache_at_ = -1e9, last_merge_ = -1e18, last_ckpt_ = 0; bool dirty_ = false;
  std::map<std::string, Acc> acc_; std::mutex mu_; std::condition_variable cv_; std::deque<std::shared_ptr<Pending>> q_; bool run_ = false; std::thread th_;
};

}  // namespace swarm::islands
