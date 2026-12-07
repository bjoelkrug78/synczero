// What an island needs that has nothing to do with networks: the codecs for the model's weights and for the CHANGE of the weights (the pseudo-gradient), the outer step that applies it, and IslandCore - the local training
// of one island. Used by `synczero island` / the coordinator (src/islands.hpp) and by the browser's WebAssembly module (web/helper_core.cpp), which has no sockets: so nothing here may include net.hpp.
#pragma once
#include <mutex>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#include "bpe.hpp"
#include "model.hpp"
#include "train.hpp"

namespace swarm::islands {
using Getter = std::function<float*(const std::string&)>;
using CGetter = std::function<const float*(const std::string&)>;
using Tensors = std::map<std::string, std::vector<float>>;

inline std::string pack_weights(const Config& c, const CGetter& get) { std::string o; for (auto& s : model_specs(c)) o.append((const char*)get(s.name), spec_numel(s) * 4); return o; }
inline bool unpack_weights(const Config& c, const std::string& pl, const Getter& dst) {
  size_t total = 0; for (auto& s : model_specs(c)) total += spec_numel(s) * 4; if (pl.size() != total) return false;
  size_t off = 0; for (auto& s : model_specs(c)) { memcpy(dst(s.name), pl.data() + off, spec_numel(s) * 4); off += spec_numel(s) * 4; } return true;
}
// PARTS (expert islands): an island may train only a PART of the model and send only that part. "all" = everything; "base" = everything that is not an expert (attention, embeddings, norms, routers);
// "e<J>" = expert J of every block (the tensors lN.eJ.w1 / w3 / w2, or lNgG.eJ.* in a group shard). The parts of different experts do not overlap: their updates need no averaging against each other.
inline bool part_has(const std::string& part, const std::string& name) {
  if (part.empty() || part == "all") return true;
  const size_t p = name.find(".e"); const bool expert = p != std::string::npos && p + 2 < name.size() && isdigit((unsigned char)name[p + 2]);
  if (part == "base") return !expert;
  if (part == "router") return name.size() >= 7 && name.compare(name.size() - 7, 7, ".router") == 0;
  if (part[0] == 'e' && part.size() > 1) return name.find("." + part + ".") != std::string::npos;
  return false;
}
inline bool valid_part(const Config& c, const std::string& part) { if (part == "all" || part == "base") return true; if (part == "router") return c.experts > 0; if (part.size() < 2 || part[0] != 'e') return false; for (size_t i = 1; i < part.size(); i++) if (!isdigit((unsigned char)part[i])) return false; return c.experts > 0 && atoi(part.c_str() + 1) < c.experts; }
// The work an island is given with the model: which part, and a unit number (it seeds the island's batches, so every unit sees other text). A coordinator hands the parts out in turn: with experts, one expert after the other.
class WorkPlan {
 public:
  WorkPlan() {}
  // mode "experts": the experts and "base" in turn. Mode "cycle": by day the experts only, by NIGHT (the night() callback) the spine only - first the router, with the experts held fixed, then "base" - so that the experts a day of
  // work has changed and the router that chooses between them are brought back into agreement, and an expert is never trained against a spine that changes under it.
  WorkPlan(const Config& c, const std::string& mode) {
    if ((mode == "experts" || mode == "cycle") && c.experts > 0) { for (int e = 0; e < c.experts; e++) day_.push_back("e" + std::to_string(e)); if (mode == "experts") day_.push_back("base"); else { night_.push_back("router"); night_.push_back("base"); } }
    for (auto* v : {&day_, &night_}) for (auto& p : *v) { tok_[p] = 0; assigned_[p] = 0; done_[p] = 0; } cycle_ = mode == "cycle";
  }
  WorkPlan(const WorkPlan& o) { *this = o; }
  WorkPlan& operator=(const WorkPlan& o) { std::lock_guard<std::mutex> a(mu_); std::lock_guard<std::mutex> b(o.mu_); day_ = o.day_; night_ = o.night_; cycle_ = o.cycle_; night = o.night; on_credit = o.on_credit; tok_ = o.tok_; assigned_ = o.assigned_; done_ = o.done_; mean_ = o.mean_; nd_ = o.nd_; n_ = o.n_; spine_at_ = o.spine_at_; return *this; }
  std::function<void(const std::string& part, double tokens)> on_credit;   // told of every update that was taken in (the leader keeps a version per part)
  std::function<bool()> night;   // set for mode "cycle": is it the spine's time (the merge window)?
  // The part that has had the fewest tokens trained so far (counting what is out being trained now): fast and slow helpers, and helpers that come and go, all leave every part with about the same work.
  std::string assign(long& unit) {
    std::lock_guard<std::mutex> lk(mu_); unit = ++n_; const bool nt = cycle_ && night && night(); const std::vector<std::string>& v = nt && !night_.empty() ? night_ : day_; if (v.empty()) return "all";
    const double est = std::max(1.0, mean_); std::string best; double bs = 1e300;
    for (auto& p : v) { const double sc = tok_[p] + (double)(assigned_[p] - done_[p]) * est; if (sc < bs - 1e-9) { bs = sc; best = p; } }
    assigned_[best]++; return best;
  }
  void credit(const std::string& part, double tokens) { if (on_credit) on_credit(part, tokens); std::lock_guard<std::mutex> lk(mu_); if (part == "router" || part == "base" || part == "all") spine_at_ = unix_now(); auto it = tok_.find(part); if (it == tok_.end()) return; it->second += tokens; done_[part]++; nd_++; mean_ += (tokens - mean_) / (double)nd_; }
  long long spine() const { std::lock_guard<std::mutex> lk(mu_); return spine_at_; }   // the time (seconds since 1970) the spine - router, attention, embeddings - last changed here: an expert trained against another spine is out of step
  std::map<std::string, double> trained() const { std::lock_guard<std::mutex> lk(mu_); return tok_; }
 private:
  static long long unix_now() { return (long long)std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count(); }
  std::vector<std::string> day_, night_; bool cycle_ = false; std::map<std::string, double> tok_; std::map<std::string, long> assigned_, done_; double mean_ = 0; long nd_ = 0; long n_ = 0; long long spine_at_ = 0; mutable std::mutex mu_;
};
// base - theta, per tensor: raw float32, or int8 with one float scale per tensor (scale = max|d| / 127, rounded half away from zero).
inline std::string encode_delta(const Config& c, const CGetter& base, const CGetter& theta, bool q8, const std::string& part = "all") {
  std::string o;
  for (auto& s : model_specs(c)) {
    if (!part_has(part, s.name)) continue;
    const size_t n = spec_numel(s); const float *b = base(s.name), *t = theta(s.name); std::vector<float> d(n); float mx = 0; for (size_t i = 0; i < n; i++) { d[i] = b[i] - t[i]; mx = std::max(mx, std::fabs(d[i])); }
    if (!q8) { o.append((const char*)d.data(), n * 4); continue; }
    const float sc = mx / 127.f; o.append((const char*)&sc, 4);
    for (size_t i = 0; i < n; i++) { int v = sc > 0 ? (int)std::lround(d[i] / sc) : 0; v = std::max(-127, std::min(127, v)); o.push_back((char)(int8_t)v); }
  }
  return o;
}
inline bool decode_delta(const Config& c, const std::string& pl, bool q8, Tensors& out, const std::string& part = "all") {   // (only the tensors of the part are in `out`)
  size_t off = 0; out.clear();
  for (auto& s : model_specs(c)) {
    if (!part_has(part, s.name)) continue;
    const size_t n = spec_numel(s); auto& d = out[s.name]; d.resize(n);
    if (!q8) { if (off + n * 4 > pl.size()) return false; memcpy(d.data(), pl.data() + off, n * 4); off += n * 4; continue; }
    if (off + 4 + n > pl.size()) return false; float sc; memcpy(&sc, pl.data() + off, 4); off += 4; for (size_t i = 0; i < n; i++) d[i] = sc * (float)(int8_t)pl[off + i]; off += n;
  }
  return off == pl.size();
}
// The OUTER step on one tensor (or any slice of the model: it is element-wise): Nesterov momentum SGD on the weighted pseudo-gradient d. `v` is the momentum, carried from arrival to arrival. ONE function for the coordinator and
// for whoever applies the step shard by shard, so that the two cannot differ by a bit.
inline void outer_apply(float* w, float* v, const float* d, size_t n, float scale, float lr, float mom) {
  for (size_t i = 0; i < n; i++) { const float x = d[i] * scale; v[i] = mom * v[i] + x; w[i] -= lr * (x + mom * v[i]); }
}
inline float stale_weight(long stale, float alpha) { return alpha > 0 && stale > 0 ? (float)std::pow(1.0 + (double)stale, -(double)alpha) : 1.f; }

// The training an island does, without any networking: the weights it was given, the text it trains on, Adam's state that lives on between rounds. `synczero island` (below) and the browser's WebAssembly module
// (web/helper_core.cpp) are two skins on this one class, so they compute the same bits.
class IslandCore {
 public:
  Config c; std::unique_ptr<bpe::Tokenizer> tk; std::string data; size_t ntr = 0; long local = 0;
  // the shape of the model (the reply of HELLO: "vocab d layers heads ctx ff"), the tokenizer text ("" = byte-level), the text to train on, this island's name (it seeds the batches)
  bool init(const std::string& shape_line, const std::string& tokenizer_text, const std::string& text, const std::string& id, std::string& err) {
    { std::istringstream is(shape_line); is >> c.vocab >> c.d >> c.layers >> c.heads >> c.ctx >> FfTok{c}; if (!is) { err = "cannot read the model's shape"; return false; } }
    if (!tokenizer_text.empty()) { tk = std::make_unique<bpe::Tokenizer>(); if (!bpe::Tokenizer::parse(tokenizer_text, *tk)) { err = "the swarm's tokenizer cannot be read"; return false; } }
    data = text; if (data.size() < (size_t)c.ctx * 4 + 64) { err = "too little text to train on"; return false; }
    ntr = data.size() * 9 / 10; for (auto& sp : model_specs(c)) { store_[sp.name].assign(spec_numel(sp), 0.f); base_[sp.name].assign(spec_numel(sp), 0.f); }
    m_ = std::make_unique<Model>(c, [this](const std::string& n) { return store_.at(n).data(); });
    seed_ = 1469598103934665603ull; for (char ch : id) { seed_ ^= (unsigned char)ch; seed_ *= 1099511628211ull; } seed_ %= 1000000007ull; seed0_ = seed_; return true;
  }
  bool set_weights(const std::string& payload) { if (!unpack_weights(c, payload, [this](const std::string& n) { return store_.at(n).data(); })) return false; for (auto& [n, v] : store_) base_[n] = v; return true; }
  float train(int steps, int batch, float lr) {   // `steps` local steps from the weights set last; returns the last loss
    float loss = 0;
    for (int k = 0; k < steps; k++) {
      std::vector<char> allow; const std::vector<char>* ap = nullptr;
      if (expert_dropout > 0 && c.experts > c.topk) { allow.assign(c.experts, 1); uint64_t x = (seed_ + (uint64_t)local) * 6364136223846793005ull + 1442695040888963407ull; int keep = c.experts;
        for (int e = 0; e < c.experts && keep > c.topk; e++) { x = x * 6364136223846793005ull + 1442695040888963407ull; if ((float)((x >> 40) & 0xFFFFFF) / 16777216.f < expert_dropout && !(part_.size() > 1 && part_[0] == 'e' && atoi(part_.c_str() + 1) == e)) { allow[e] = 0; keep--; } } ap = &allow; }
      MoeAllowScope mask(ap); m_->zero_grads(); const auto b = tk ? sample_batch_tokens(*tk, data, ntr, c.ctx, batch, seed_, (int)local) : sample_batch(data, ntr, c.ctx, batch, seed_, (int)local); loss = (float)m_->fwd_bwd_groups(b, c.ctx, 1) / batch;
      m_->adam_step(lr_at((int)local + 1, 0, lr)); local++;
      for (auto& n : frozen_) store_[n] = base_[n];   // (a part island: whatever is not its part is put back, so the next step computes with the shared weights)
    }
    return loss;
  }
  // A round with a TIME budget instead of a number of steps: trains until `seconds` have passed (at least one step, in chunks of `chunk` steps), so that a slow machine and a fast one both finish a round in about the same
  // time; `steps_done` is what it managed (the update's weight is its tokens, so the slow machine counts for what it did).
  float train_for(double seconds, int batch, float lr, int& steps_done, int chunk = 2) {
    const auto t0 = std::chrono::steady_clock::now(); float loss = 0; steps_done = 0;
    do { loss = train(chunk, batch, lr); steps_done += chunk; } while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds);
    return loss;
  }
  std::string delta(bool q8) const { return encode_delta(c, [this](const std::string& n) { return (const float*)base_.at(n).data(); }, [this](const std::string& n) { return (const float*)store_.at(n).data(); }, q8, part_); }
  // The work unit: which part to train (the others stay at the shared weights) and the unit number (other batches for every unit).
  void set_work(const std::string& part, long unit) { part_ = part.empty() ? "all" : part; unit_ = unit; seed_ = seed0_; for (char ch : std::to_string(unit)) { seed_ ^= (unsigned char)ch; seed_ *= 1099511628211ull; } seed_ %= 1000000007ull; frozen_.clear(); if (part_ != "all") for (auto& kv : store_) if (!part_has(part_, kv.first)) frozen_.push_back(kv.first); }
  bool set_text(const std::string& text) { if (text.size() < (size_t)c.ctx * 4 + 64) return false; data = text; ntr = data.size() * 9 / 10; return true; }   // other text for the next rounds (the weights and Adam stay)
  float expert_dropout = 0;   // EXPERT DROPOUT (src/model.hpp, moe_allow): each step, each expert (but this island's own) is masked with this probability, so that the model learns to work when an expert is missing
  const std::string& part() const { return part_; }
  const Tensors& current() const { return store_; }
  const Tensors& shared() const { return base_; }
 private:
  Tensors store_, base_; std::unique_ptr<Model> m_; uint64_t seed_ = 0, seed0_ = 0; std::string part_ = "all"; long unit_ = 0; std::vector<std::string> frozen_;
};

}  // namespace swarm::islands
