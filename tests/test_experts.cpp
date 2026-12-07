// The expert profile (src/expert_profile.hpp): exact counts of what the router does, the same on every run; favourites and the best expert of a text from synthetic counts.
#include <cstdio>
#include "expert_profile.hpp"
using namespace swarm;
static int fails = 0, checks = 0;
#define CHECK(c) do { checks++; if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
int main() {
  Config c; c.d = 32; c.layers = 2; c.heads = 2; c.ctx = 24; c.ff = 64; c.experts = 4; c.topk = 2; std::map<std::string, std::vector<float>> w;
  for (auto& s : model_specs(c)) { w[s.name].assign(spec_numel(s), 0.f); init_tensor(c, s.name, w[s.name].data(), w[s.name].size(), 11, 0.08f); }
  Model m(c, [&](const std::string& n) { return w.at(n).data(); });
  std::string text; uint32_t x = 7; for (int i = 0; i < 3000; i++) { x = x * 1664525u + 1013904223u; text += (char)('a' + (x >> 24) % 20); }
  auto run = [&]() { ExpertProfile p; p.init(c.experts, c.topk); std::vector<int> seq(c.ctx + 1); for (int win = 0; win < 20; win++) { for (int k = 0; k <= c.ctx; k++) seq[k] = (unsigned char)text[win * 100 + k]; p.add_window(m, seq.data(), c.ctx); } return p; };
  const ExpertProfile a = run(), b = run();
  CHECK(moe_tap() == nullptr);                                                     // the tap is put away again
  CHECK(a.total == 20.0 * c.ctx * c.layers * c.topk);                              // every token of every window, in every block, picked topk experts
  CHECK(a.slots == b.slots && a.tok == b.tok);                                     // the same text gives the same profile
  { double s = 0; for (double v : a.shares()) s += v; CHECK(std::fabs(s - 1.0) < 1e-12); }
  CHECK(a.balance() >= 1.0 && a.balance() <= (double)c.experts + 1e-9);
  { double per_token = 0; for (auto& kv : a.tok) for (double v : kv.second) per_token += v; CHECK(per_token == a.total); }
  // favourites and the best expert from counts made by hand: token 5 goes to expert 1 every time, token 6 half-half
  ExpertProfile h; h.init(2, 1); h.slots = {10, 30}; h.total = 40; h.tok[5] = {0, 20}; h.tok[6] = {10, 10}; h.tok[7] = {0, 2};
  { const auto f = h.favourites(1, 5, 4); CHECK(f.size() == 2 && f[0].first == 5 && f[1].first == 6); CHECK(std::fabs(f[0].second - (1.0 / 0.75)) < 1e-12); CHECK(h.favourites(0, 5, 4).size() == 1 && h.favourites(0, 5, 4)[0].first == 6); }
  { double sh = 0; CHECK(best_expert({0.1, 0.6, 0.3}, &sh) == 1 && sh == 0.6); CHECK(best_expert({0.4, 0.4, 0.2}) == 0); }
  printf("%d checks, %d failed\n", checks, fails); return fails ? 1 : 0;
}
