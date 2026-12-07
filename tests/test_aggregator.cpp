// The aggregator (src/aggregator.hpp): helpers' float32 updates combined into one weighted mean that goes upstream with the number of helpers behind it; exact weights by hand; the swarm's outer step on the combined
// update equals the step on the plain mean; int8 updates are refused; a tree of two aggregators.
#include <atomic>
#include <cstdio>
#include <thread>
#include "aggregator.hpp"
using namespace swarm;
static int fails = 0, checks = 0;
#define CHECK(c) do { checks++; if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
struct Mem { Config c; islands::Tensors w; Mem(const Config& cfg) : c(cfg) { for (auto& s : model_specs(c)) w[s.name].assign(spec_numel(s), 0.f); } float* get(const std::string& n) { return w.at(n).data(); } };
static std::string delta_of(const Config& c, float value) { Mem a(c), b(c); for (auto& kv : a.w) for (auto& x : kv.second) x = value; return islands::encode_delta(c, [&](const std::string& n) { return (const float*)a.get(n); }, [&](const std::string& n) { return (const float*)b.get(n); }, false); }
int main() {
  Config c; c.d = 32; c.layers = 2; c.heads = 2; c.ctx = 24; c.ff = 64; Mem g(c); for (auto& kv : g.w) for (auto& x : kv.second) x = 1.f;
  // 1) exact weights with a fake upstream that records what it is sent
  { std::string seen_line, seen_pl; std::mutex m; Mem up(c);
    islands::Aggregator agg([&](const std::string& line, const std::string& pl, std::string& out) -> std::string {
      out.clear(); if (line.rfind("ISLAND HELLO", 0) == 0) return "OK 256 32 2 2 24 64 5"; if (line == "ISLAND PULL") { out = islands::pack_weights(c, [&](const std::string& n) { return (const float*)g.get(n); }); return "OK 5"; }
      std::lock_guard<std::mutex> lk(m); seen_line = line; seen_pl = pl; return "OK 6"; }, 0.3);
    agg.allow_any = true; agg.expect = [] { return 2; }; std::string err; CHECK(agg.start(err));
    std::string out, r1, r2; const std::string d1 = delta_of(c, 1.f), d2 = delta_of(c, 3.f);
    std::thread a([&] { std::string o; r1 = agg.handle("ISLAND PUSH 5 f32 100", d1, "", o); }), b([&] { std::string o; r2 = agg.handle("ISLAND PUSH 5 f32 300", d2, "", o); }); a.join(); b.join();
    CHECK(r1.rfind("OK 6", 0) == 0 && r2.rfind("OK 6", 0) == 0); CHECK(seen_line == "ISLAND PUSH 5 f32 400 2");   // one update upstream, two helpers behind it, 400 tokens
    islands::Tensors got; CHECK(islands::decode_delta(c, seen_pl, false, got)); CHECK(std::fabs(got.begin()->second[0] - (0.25f * 1.f + 0.75f * 3.f)) < 1e-6);   // tokens 100 and 300: weights 1/4 and 3/4 (of the mean)
    CHECK(agg.handle("ISLAND PUSH 5 q8 100", d1, "", out).rfind("ERR format: float32 only", 0) == 0);
    CHECK(agg.handle("ISLAND PUSH 5 f32 1", "xx", "", out).rfind("ERR the pseudo-gradient", 0) == 0);
    CHECK(agg.handle("ISLAND PULL", "", "", out) == "OK 5"); CHECK(out.size() == islands::pack_weights(c, [&](const std::string& n) { return (const float*)g.get(n); }).size());
    agg.stop(); }
  // 2) the swarm's outer step on the combined update equals the step on the plain mean of the helpers' updates (momentum 0.5, outer lr 1)
  { const int K = 6; Mem live(c); live.w = g.w; islands::Coordinator co(c, [&](const std::string& n) { return live.get(n); }, K, 1.0f, 0.5f, 0.5f); co.allow_any = true;
    islands::Aggregator agg([&](const std::string& line, const std::string& pl, std::string& out) { return co.handle(line, pl, "agg", out); }, 0.4); agg.allow_any = true; agg.expect = [&] { return K; }; std::string err; CHECK(agg.start(err));
    std::vector<std::thread> th; std::vector<std::string> ds(K), rs(K); for (int i = 0; i < K; i++) ds[i] = delta_of(c, 0.1f * (float)(i + 1));
    for (int i = 0; i < K; i++) th.emplace_back([&, i] { std::string o; rs[i] = agg.handle("ISLAND PUSH 0 f32 100", ds[i], "", o); }); for (auto& t : th) t.join();
    bool all_ok = true; for (auto& r : rs) all_ok &= r.rfind("OK", 0) == 0; CHECK(all_ok); CHECK(co.version() == 1 && co.arrivals() == 1 && agg.pushes_upstream() == 1);   // six helpers, ONE step at the swarm
    const float mean = 0.1f * 3.5f; const float want = 1.f - 1.f * (mean + 0.5f * mean);   // v = x; w -= lr (x + mom v)
    CHECK(std::fabs(live.get("l0.norm1")[0] - want) < 1e-5); agg.stop(); }
  // 3) a tree: three helpers -> aggregator A -> aggregator B (with one more helper) -> the swarm; the swarm sees one update from four helpers
  { Mem live(c); live.w = g.w; std::string seen; islands::Coordinator co(c, [&](const std::string& n) { return live.get(n); }, 4, 1.0f, 0.0f, 0.5f); co.allow_any = true;
    islands::Aggregator B([&](const std::string& line, const std::string& pl, std::string& out) { if (line.rfind("ISLAND PUSH", 0) == 0) seen = line; return co.handle(line, pl, "B", out); }, 0.4); B.allow_any = true; B.expect = [] { return 2; }; std::string err; CHECK(B.start(err));
    islands::Aggregator A([&](const std::string& line, const std::string& pl, std::string& out) { return B.handle(line, pl, "A", out); }, 0.4); A.allow_any = true; A.expect = [] { return 3; }; CHECK(A.start(err));
    std::vector<std::thread> th; std::vector<std::string> rs(4);
    for (int i = 0; i < 3; i++) th.emplace_back([&, i] { std::string o; rs[i] = A.handle("ISLAND PUSH 0 f32 100", delta_of(c, 0.4f), "", o); }); th.emplace_back([&] { std::string o; rs[3] = B.handle("ISLAND PUSH 0 f32 100", delta_of(c, 0.4f), "", o); });
    for (auto& t : th) t.join(); bool all_ok = true; for (auto& r : rs) all_ok &= r.rfind("OK", 0) == 0; CHECK(all_ok); CHECK(co.arrivals() == 1); CHECK(seen == "ISLAND PUSH 0 f32 400 4");
    CHECK(std::fabs(live.get("l0.norm1")[0] - (1.f - 0.4f)) < 1e-5);   // (four helpers with the same update 0.4, no momentum: the mean is 0.4)
    A.stop(); B.stop(); }
  printf("%d checks, %d failed\n", checks, fails); return fails ? 1 : 0;
}
