// An AGGREGATOR: a node of the tree between the helpers and the swarm. Downstream it is an island coordinator (the same protocol, so native islands and the browser door connect to it unchanged); upstream it is ONE island.
// Its members' float32 updates that arrive within a window are combined - each weighted by how old its base is and by the tokens it trained - into ONE update, the weighted mean, which it pushes upstream with the number
// of helpers behind it (ISLAND PUSH <base> f32 <tokens> <members>). The swarm's holders then apply a handful of updates per round instead of one per helper, and an aggregator can sit under another aggregator.
//   members -> aggregator -> aggregator -> ... -> the coordinator (holders)          `synczero islands aggregate --upstream HOST:PORT --port P [--web-port W] [--window 5]`
// The model it hands out is the upstream's last published one (cached; looked at again after refresh_s). Everything is float32.
#pragma once
#include "islands.hpp"

namespace swarm::islands {

class Aggregator {
 public:
  using Upstream = std::function<std::string(const std::string& line, const std::string& payload, std::string& out)>;   // the reply line ("OK ..." / "ERR ..."); `out`: its payload
  Aggregator(Upstream up, double window_s = 5, size_t max_batch = 256) : up_(std::move(up)), window_s_(window_s), max_batch_(max_batch) {}
  ~Aggregator() { stop(); }
  std::set<std::string> allow; bool allow_any = false, allow_web = false; std::function<void(const std::string&)> log = [](const std::string&) {};
  std::function<int()> expect; float alpha = 0.5f; long max_stale = 0; double refresh_s = 20;
  bool start(std::string& err) {
    std::string out; const std::string r = up_("ISLAND HELLO aggregator", "", out); if (r.rfind("OK", 0) != 0) { err = "the upstream said: " + r; return false; }
    { std::istringstream is(r.substr(2)); is >> c_.vocab >> c_.d >> c_.layers >> c_.heads >> c_.ctx >> FfTok{c_}; if (!is) { err = "cannot read the upstream's model shape"; return false; } is >> top_; }
    tok_ = out; if (!pull_locked(err)) return false; run_ = true; th_ = std::thread([this] { loop(); }); return true;
  }
  void stop() { { std::lock_guard<std::mutex> lk(mu_); if (!run_) return; run_ = false; for (auto& p : q_) { p->reply = "ERR stopping: push to the next one"; p->done = true; } q_.clear(); } cv_.notify_all(); if (th_.joinable()) th_.join(); }
  const Config& config() const { return c_; }
  long version() { std::lock_guard<std::mutex> lk(mu_); return top_; }
  long arrivals() { std::lock_guard<std::mutex> lk(mu_); return arrivals_; }
  double tokens() { std::lock_guard<std::mutex> lk(mu_); return tokens_; }
  long pushes_upstream() { std::lock_guard<std::mutex> lk(mu_); return pushes_; }
  std::string handle(const std::string& line, const std::string& payload, const std::string& peer, std::string& out) {
    out.clear(); std::istringstream is(line); std::string a, cmd; is >> a >> cmd; if (a != "ISLAND") return "ERR not an island request";
    if (!allow_any && !(allow_web && peer.rfind("web:", 0) == 0) && !(peer.size() == 64 && allow.count(peer))) { log("refused " + (peer.empty() ? std::string("an unsecured connection") : "the key " + peer)); return "ERR not allowed"; }
    if (cmd == "HELLO") { std::lock_guard<std::mutex> lk(mu_); out = tok_; return "OK " + std::to_string(c_.vocab) + " " + std::to_string(c_.d) + " " + std::to_string(c_.layers) + " " + std::to_string(c_.heads) + " " + std::to_string(c_.ctx) + " " + ffs(c_) + " " + std::to_string(cache_ver_); }
    if (cmd == "PULL") {
      std::lock_guard<std::mutex> lk(mu_); if (steady() - cache_at_ > refresh_s) { std::string e; pull_locked(e); }
      if (cache_.empty()) return "ERR the upstream's model is not available yet: try again"; out = cache_; return "OK " + std::to_string(cache_ver_);
    }
    if (cmd == "PUSH") {
      auto p = std::make_shared<Pending>(); std::string fmt; is >> p->base >> fmt >> p->tokens >> p->members; if (p->members < 1) p->members = 1;
      if (fmt != "f32") return "ERR format: float32 only - training is float32 everywhere, int8 is for inference only";
      { Tensors d; if (!decode_delta(c_, payload, false, d)) return "ERR the pseudo-gradient has the wrong size for this model"; } p->payload = payload;
      std::unique_lock<std::mutex> lk(mu_); if (!run_) return "ERR stopping: push to the next one"; q_.push_back(p); cv_.notify_all();
      if (!cv_.wait_for(lk, std::chrono::seconds(900), [&] { return p->done; })) return "ERR timeout: the swarm did not answer in time"; return p->reply;
    }
    return "ERR unknown island request";
  }
 private:
  struct Pending { std::string payload, reply; long base = 0, members = 1; double tokens = 0; bool done = false; long stale = 0; float w = 1.f; };
  static double steady() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
  bool pull_locked(std::string& err) {   // (mu_ held, or before the thread starts) the upstream's model, and which version it is
    std::string out; const std::string r = up_("ISLAND PULL", "", out); if (r.rfind("OK", 0) != 0) { err = "the upstream said: " + r; return false; }
    cache_.swap(out); cache_ver_ = atol(r.c_str() + 3); cache_at_ = steady(); top_ = std::max(top_, cache_ver_); return true;
  }
  void loop() {
    std::unique_lock<std::mutex> lk(mu_);
    while (run_) {
      cv_.wait(lk, [&] { return !run_ || !q_.empty(); }); if (!run_) break;
      const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds((long)(window_s_ * 1000));
      cv_.wait_until(lk, until, [&] { return !run_ || q_.size() >= std::min(max_batch_, (size_t)std::max(1, expect ? expect() : 1)); }); if (!run_) break;
      std::vector<std::shared_ptr<Pending>> take; while (!q_.empty() && take.size() < max_batch_) { take.push_back(q_.front()); q_.pop_front(); }
      const long L = top_; std::vector<std::shared_ptr<Pending>> keep;
      for (auto& p : take) {
        const long stale = L - p->base;
        if (p->base < 0 || p->base > L) { p->reply = "ERR stale: unknown base version"; p->done = true; continue; }
        if (max_stale > 0 && stale > max_stale) { p->reply = "ERR stale: your weights are " + std::to_string(stale) + " versions old (the limit is " + std::to_string(max_stale) + "): pull again"; p->done = true; continue; }
        p->stale = stale; p->w = stale_weight(stale, alpha); keep.push_back(p);
      }
      cv_.notify_all(); if (keep.empty()) continue;
      double U = 0, tok = 0; for (auto& p : keep) { U += (double)p->members; tok += p->tokens; } const double mean_tok = std::max(1.0, tok / U);
      Tensors sum; bool first = true; std::vector<std::shared_ptr<Pending>> used;
      for (auto& p : keep) {
        Tensors d; if (!decode_delta(c_, p->payload, false, d)) { p->reply = "ERR the pseudo-gradient has the wrong size"; p->done = true; continue; }
        const float f = p->w * (float)p->members * (float)(std::max(1.0, p->tokens / (double)p->members) / mean_tok) / (float)U;
        if (first) { for (auto& kv : d) sum[kv.first].assign(kv.second.size(), 0.f); first = false; }
        for (auto& kv : d) { auto& v = sum[kv.first]; for (size_t k = 0; k < v.size(); k++) v[k] += f * kv.second[k]; } p->w = f; used.push_back(p);
      }
      if (used.empty()) { cv_.notify_all(); continue; }
      std::string pl; for (auto& sp : model_specs(c_)) pl.append((const char*)sum.at(sp.name).data(), sum.at(sp.name).size() * 4);
      long Uc = 0; for (auto& p : used) Uc += p->members;
      lk.unlock(); std::string out; const std::string r = up_("ISLAND PUSH " + std::to_string(L) + " f32 " + std::to_string((long)tok) + " " + std::to_string(Uc), pl, out); lk.lock();
      pushes_++;
      if (r.rfind("OK", 0) == 0) { std::istringstream is(r.substr(2)); long ver = 0; is >> ver; top_ = std::max(top_, ver); arrivals_ += (long)used.size(); tokens_ += tok;
        for (auto& p : used) p->reply = "OK " + std::to_string(top_) + " " + std::to_string(p->stale) + " " + std::to_string(p->w);
        char b[200]; snprintf(b, sizeof b, "combined %zu arrival(s) (%ld helpers, %.0f tokens) into one update -> version %ld", used.size(), Uc, tok, ver); log(b);
        cache_at_ = -1e9;   // (the upstream moved on: look at its model again at the next pull)
      } else { for (auto& p : used) p->reply = r; log("the upstream refused the combined update: " + r.substr(0, 100)); cache_at_ = -1e9; }
      for (auto& p : used) p->done = true; cv_.notify_all();
    }
  }
  Upstream up_; double window_s_; size_t max_batch_; Config c_; std::string tok_, cache_; long cache_ver_ = 0, top_ = 0, arrivals_ = 0, pushes_ = 0; double tokens_ = 0, cache_at_ = -1e9;
  std::mutex mu_; std::condition_variable cv_; std::deque<std::shared_ptr<Pending>> q_; bool run_ = false; std::thread th_;
};

}  // namespace swarm::islands
