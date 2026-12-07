// The expert profile (src/expert_profile.hpp): exact counts of what the router does, the same on every run; favourites and the best expert of a text from synthetic counts.
#include <cstdio>
#include "expert_profile.hpp"
#include "grow.hpp"
#include "island_core.hpp"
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
  // splitting an expert (src/grow.hpp, GrowSpec::split): a model with one more expert, the new one a (slightly off) copy of expert J with a copy of J's router column; everything else exactly as it was
  { GrowSpec g; g.split = 1; TensorMap old; for (auto& kv : w) old[kv.first] = kv.second; const Config nc = grown_config(c, g); CHECK(nc.experts == 5 && nc.split == 1 && nc.topk == 2);
    const TensorMap nw = grow_tensors(c, g, old, true, 5), nm = grow_tensors(c, g, old, false, 5); for (auto& sp : model_specs(nc)) CHECK(nw.at(sp.name).size() == spec_numel(sp));
    bool same = true; double worst = 0; for (auto& sp : model_specs(c)) { if (sp.name.find(".router") != std::string::npos) continue; same &= nw.at(sp.name) == old.at(sp.name); } CHECK(same);   // (the old experts, attention, embeddings: bit for bit)
    for (int l = 0; l < c.layers; l++) { const auto& a = old.at("l" + std::to_string(l) + ".e1.w1"); const auto& b = nw.at("l" + std::to_string(l) + ".e4.w1"); for (size_t i = 0; i < a.size(); i++) worst = std::max(worst, (double)std::fabs(b[i] - a[i]) / (std::fabs(a[i]) + 1e-12)); }
    CHECK(worst <= 0.0101);                                                        // a copy, within the relative noise
    { const auto& r0 = old.at("l0.router"); const auto& r1 = nw.at("l0.router"); bool cols = r1.size() == r0.size() / 4 * 5; for (size_t i = 0; i < r0.size() / 4 && cols; i++) { for (int e = 0; e < 4; e++) cols &= r1[i * 5 + e] == r0[i * 4 + e]; cols &= std::fabs(r1[i * 5 + 4] - r0[i * 4 + 1] * 0.96f) < 1e-6f; } CHECK(cols); }
    { double sum = 0; for (float f : nm.at("l0.e4.w1")) sum += std::fabs(f); CHECK(sum == 0); }   // Adam's moments: the new expert starts at zero
    std::map<std::string, std::vector<float>> w5; for (auto& kv : nw) w5[kv.first] = kv.second; Model m5(nc, [&](const std::string& n) { return w5.at(n).data(); }); std::vector<int> seq(c.ctx + 1); for (int k = 0; k <= c.ctx; k++) seq[k] = (unsigned char)text[k];
    const double l4 = m.fwd_bwd(seq.data(), c.ctx, 0.f), l5 = m5.fwd_bwd(seq.data(), c.ctx, 0.f); CHECK(std::isfinite(l5) && std::fabs(l5 - l4) < 1.0);   // (not function-preserving: the router may send a token to the copy instead of another expert)
    CHECK(ffs(nc) == ffs(c).substr(0, ffs(c).size()) + "s1" || ffs(nc).find("x5t2s1") != std::string::npos); Config rd; std::istringstream is("64 " + ffs(nc)); (void)rd; }
  // allowed experts: a masked expert is never chosen; a mask that leaves fewer than topk is ignored; the tap and the mask are put away
  { auto prof = [&](const std::vector<char>* al) { ExpertProfile p; p.init(c.experts, c.topk); std::vector<int> seq(c.ctx + 1); MoeAllowScope sc(al); for (int win = 0; win < 10; win++) { for (int k = 0; k <= c.ctx; k++) seq[k] = (unsigned char)text[win * 100 + k]; p.add_window(m, seq.data(), c.ctx); } return p; };
    const std::vector<char> only013 = {1, 0, 1, 1}, one = {1, 0, 0, 0}; const ExpertProfile all = prof(nullptr), masked = prof(&only013), ignored = prof(&one);
    CHECK(masked.slots[1] == 0 && masked.slots[0] > 0 && masked.slots[2] > 0 && masked.slots[3] > 0); CHECK(masked.total == all.total);   // (the same number of slots: they went elsewhere)
    CHECK(ignored.slots == all.slots); CHECK(moe_allow() == nullptr); }
  // part "router", and the cycle: experts by day, router then base by night; the spine's time moves only when the spine is trained
  { Config m2 = c; CHECK(islands::part_has("router", "l0.router") && !islands::part_has("router", "l0.e1.w1") && !islands::part_has("router", "tok_emb") && islands::valid_part(m2, "router") && !islands::valid_part(Config(), "router"));
    bool night = false; islands::WorkPlan cy(m2, "cycle"); cy.night = [&] { return night; }; long u = 0; for (int i = 0; i < 6; i++) { const std::string p = cy.assign(u); CHECK(p[0] == 'e'); } CHECK(cy.spine() == 0);
    cy.credit("e0", 100); CHECK(cy.spine() == 0); night = true; CHECK(cy.assign(u) == "router"); CHECK(cy.assign(u) == "base"); cy.credit("router", 50); CHECK(cy.spine() > 1700000000LL); night = false; CHECK(cy.assign(u)[0] == 'e'); }
  // expert dropout while training: deterministic, finite, and an island of expert 1 never masks expert 1
  { std::string text2; for (int i = 0; i < 4000; i++) text2 += (char)('a' + (i * 5 + i / 3) % 26); auto run = [&](float dr) { islands::IslandCore core; std::string e2; if (!core.init("256 32 2 2 24 " + ffs(c), "", text2, "x", e2)) return std::string("init");
      std::map<std::string, std::vector<float>> w0; for (auto& sp : model_specs(c)) { w0[sp.name].assign(spec_numel(sp), 0.f); init_tensor(c, sp.name, w0[sp.name].data(), w0[sp.name].size(), 3, 0.08f); }
      core.set_weights(islands::pack_weights(c, [&](const std::string& n) { return (const float*)w0.at(n).data(); })); core.set_work("e1", 2); core.expert_dropout = dr; const float l = core.train(6, 4, 3e-3f); if (!std::isfinite(l)) return std::string("nan"); return core.delta(false); };
    const std::string a = run(0.5f), b = run(0.5f), n0 = run(0.f); CHECK(a != "nan" && a != "init" && a == b); CHECK(n0 != a); }
  printf("%d checks, %d failed\n", checks, fails); return fails ? 1 : 0;
}
