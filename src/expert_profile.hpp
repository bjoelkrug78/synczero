// WHAT EACH EXPERT IS EXPERT IN (docs/EXPERTS.md): run text through the model and look at what the router does. For every token the router picks `topk` experts in every block; this counts them - per expert, per token,
// per chunk of text. From the counts: how much of the load each expert takes (its share), which tokens it is the favourite for (the ones it takes far more often than its share would give), and, per corpus chunk, the
// experts that chunk goes to. Pure arithmetic on routing decisions: no sampling, no randomness, the same text gives the same profile on every machine.
#pragma once
#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <vector>
#include "model.hpp"

namespace swarm {

struct ExpertProfile {
  int E = 0, K = 0; double total = 0;                       // total = token slots counted (tokens x blocks x topk)
  std::vector<double> slots;                                // per expert
  std::map<int, std::vector<double>> tok;                   // token id -> slots per expert
  void init(int experts, int topk) { E = experts; K = topk; slots.assign(E, 0.0); tok.clear(); total = 0; }
  // Run one window of T tokens through the model (forward only) and count where every token went.
  void add_window(Model& m, const int* seq, int T) {
    std::function<void(int, int, const std::vector<int>&, int)> tap = [&](int, int R, const std::vector<int>& idx, int k) {
      for (int r = 0; r < R && r < T; r++) for (int j = 0; j < k; j++) { const int e = idx[(size_t)r * k + j]; if (e < 0 || e >= E) continue; slots[e] += 1; total += 1; auto& v = tok[seq[r]]; if (v.empty()) v.assign(E, 0.0); v[e] += 1; }
    };
    moe_tap() = &tap; try { m.fwd_bwd(seq, T, 0.f); } catch (...) { moe_tap() = nullptr; throw; } moe_tap() = nullptr;
  }
  std::vector<double> shares() const { std::vector<double> s(E, 0.0); if (total > 0) for (int e = 0; e < E; e++) s[e] = slots[e] / total; return s; }
  // 1.0 = perfectly even; E = one expert takes everything (the same figure `ctl experts` shows)
  double balance() const { double mx = 0; for (double x : slots) mx = std::max(mx, x); return total > 0 ? mx * E / total : 1.0; }
  // The tokens expert e is the favourite for: seen at least `min_count` times in all, ranked by how much more often than the average token they go to e (lift = P(e | token) / P(e)).
  std::vector<std::pair<int, double>> favourites(int e, int top, double min_count = 4) const {
    std::vector<std::pair<int, double>> v; const double pe = total > 0 ? slots[e] / total : 0; if (pe <= 0) return v;
    for (auto& [t, c] : tok) { double n = 0; for (double x : c) n += x; if (n < min_count || c[e] <= 0) continue; v.push_back({t, (c[e] / n) / pe}); }
    std::sort(v.begin(), v.end(), [](const std::pair<int, double>& a, const std::pair<int, double>& b) { return a.second > b.second || (a.second == b.second && a.first < b.first); }); if ((int)v.size() > top) v.resize(top); return v;
  }
};

// The expert a chunk of text goes to most, and how much of it (its shares from a profile of the chunk's windows).
inline int best_expert(const std::vector<double>& shares, double* share = nullptr) { int b = 0; for (size_t e = 1; e < shares.size(); e++) if (shares[e] > shares[b]) b = (int)e; if (share) *share = shares.empty() ? 0 : shares[b]; return b; }

}  // namespace swarm
