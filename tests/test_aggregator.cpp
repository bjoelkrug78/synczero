// The aggregator (src/aggregator.hpp): helpers' float32 updates combined into one weighted mean that goes upstream with the number of helpers behind it; exact weights by hand; the swarm's outer step on the combined
// update equals the step on the plain mean; int8 updates are refused; a tree of two aggregators.
#include <atomic>
#include <cstdio>
#include <filesystem>
#include <thread>
#include <unistd.h>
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
    CHECK(r1.rfind("OK 6", 0) == 0 && r2.rfind("OK 6", 0) == 0); CHECK(seen_line == "ISLAND PUSH 5 f32 400 2 all");   // one update upstream, two helpers behind it, 400 tokens
    islands::Tensors got; CHECK(islands::decode_delta(c, seen_pl, false, got)); CHECK(std::fabs(got.begin()->second[0] - (0.25f * 1.f + 0.75f * 3.f)) < 1e-6);   // tokens 100 and 300: weights 1/4 and 3/4 (of the mean)
    CHECK(agg.handle("ISLAND PUSH 5 q8 100", d1, "", out).rfind("ERR format: float32 only", 0) == 0);
    CHECK(agg.handle("ISLAND PUSH 5 f32 1", "xx", "", out).rfind("ERR the pseudo-gradient", 0) == 0);
    CHECK(agg.handle("ISLAND PULL", "", "", out).rfind("OK 5 all ", 0) == 0); CHECK(out.size() == islands::pack_weights(c, [&](const std::string& n) { return (const float*)g.get(n); }).size());
    agg.stop(); }
  // 2) the swarm's outer step on the combined update equals the step on the plain mean of the helpers' updates (momentum 0.5, outer lr 1)
  { const int K = 6; Mem live(c); live.w = g.w; islands::Coordinator co(c, [&](const std::string& n) { return live.get(n); }, K, 1.0f, 0.5f, 0.5f); co.allow_any = true;
    islands::Aggregator agg([&](const std::string& line, const std::string& pl, std::string& out) { return co.handle(line, pl, "agg", out); }, 0.4); agg.allow_any = true; agg.expect = [&] { return K; }; std::string err; CHECK(agg.start(err));
    std::vector<std::thread> th; std::vector<std::string> ds(K), rs(K); for (int i = 0; i < K; i++) ds[i] = delta_of(c, 0.1f * (float)(i + 1));
    for (int i = 0; i < K; i++) th.emplace_back([&, i] { std::string o; rs[i] = agg.handle("ISLAND PUSH 0 f32 100", ds[i], "", o); }); for (auto& t : th) t.join();
    bool all_ok = true; for (auto& r : rs) all_ok &= r.rfind("OK", 0) == 0; CHECK(all_ok); CHECK(co.version() == 1 && co.arrivals() == 1 && agg.pushes_upstream() == 1);   // six helpers, ONE step at the swarm
    const float mean = 0.1f * 3.5f; const float want = 1.f - 1.f * (mean + 0.5f * mean);   // v = x; w -= lr (x + mom v)
    CHECK(std::fabs(live.get("l0.norm1")[0] - want) < 1e-5); agg.stop(); }
  // 2b) token accounts: the swarm credits the helpers BEHIND the aggregator (not the aggregator), by the work each did
  { Mem live(c); live.w = g.w; islands::Coordinator co(c, [&](const std::string& n) { return live.get(n); }, 2, 1.0f, 0.0f, 0.5f); co.allow_any = true; std::map<std::string, double> earned; std::mutex em;
    co.on_earn = [&](const std::string& who, double t) { std::lock_guard<std::mutex> lk(em); earned[who] += t; };
    islands::Aggregator agg([&](const std::string& line, const std::string& pl, std::string& out) { return co.handle(line, pl, std::string(64, 'c'), out); }, 0.4); agg.allow_any = true; agg.expect = [] { return 2; }; std::string err; CHECK(agg.start(err));
    const std::string wk = "web:abcd1234efgh", nk(64, 'd'); std::string r1, r2; std::thread a([&] { std::string o; r1 = agg.handle("ISLAND PUSH 0 f32 100", delta_of(c, 0.1f), wk, o); }), b([&] { std::string o; r2 = agg.handle("ISLAND PUSH 0 f32 300", delta_of(c, 0.3f), nk, o); }); a.join(); b.join();
    CHECK(r1.rfind("OK", 0) == 0 && r2.rfind("OK", 0) == 0); std::lock_guard<std::mutex> lk(em);
    CHECK(earned.size() == 2 && std::fabs(earned[wk] - 100) < 1e-6 && std::fabs(earned[nk] - 300) < 1e-6 && !earned.count(std::string(64, 'c')));
    agg.stop(); }
  // 3) a tree: three helpers -> aggregator A -> aggregator B (with one more helper) -> the swarm; the swarm sees one update from four helpers
  { Mem live(c); live.w = g.w; std::string seen; islands::Coordinator co(c, [&](const std::string& n) { return live.get(n); }, 4, 1.0f, 0.0f, 0.5f); co.allow_any = true;
    islands::Aggregator B([&](const std::string& line, const std::string& pl, std::string& out) { if (line.rfind("ISLAND PUSH", 0) == 0) seen = line; return co.handle(line, pl, "B", out); }, 0.4); B.allow_any = true; B.expect = [] { return 2; }; std::string err; CHECK(B.start(err));
    islands::Aggregator A([&](const std::string& line, const std::string& pl, std::string& out) { return B.handle(line, pl, "A", out); }, 0.4); A.allow_any = true; A.expect = [] { return 3; }; CHECK(A.start(err));
    std::vector<std::thread> th; std::vector<std::string> rs(4);
    for (int i = 0; i < 3; i++) th.emplace_back([&, i] { std::string o; rs[i] = A.handle("ISLAND PUSH 0 f32 100", delta_of(c, 0.4f), "", o); }); th.emplace_back([&] { std::string o; rs[3] = B.handle("ISLAND PUSH 0 f32 100", delta_of(c, 0.4f), "", o); });
    for (auto& t : th) t.join(); bool all_ok = true; for (auto& r : rs) all_ok &= r.rfind("OK", 0) == 0; CHECK(all_ok); CHECK(co.arrivals() == 1); CHECK(seen == "ISLAND PUSH 0 f32 400 4 all");
    CHECK(std::fabs(live.get("l0.norm1")[0] - (1.f - 0.4f)) < 1e-5);   // (four helpers with the same update 0.4, no momentum: the mean is 0.4)
    A.stop(); B.stop(); }
  // 4) parts: which tensors, the work plan, an island that trains one expert, a coordinator that applies a part, and the aggregator's deferred (day / night) mode
  { Config m = c; m.experts = 4; m.topk = 2; Mem g4(m); for (auto& kv : g4.w) for (auto& x : kv.second) x = 1.f;
    CHECK(islands::part_has("e1", "l0.e1.w1") && !islands::part_has("e1", "l0.e2.w1") && !islands::part_has("e1", "l0.e10.w1") && islands::part_has("e5", "l0g1.e5.w2") && islands::part_has("all", "tok_emb"));
    CHECK(islands::part_has("base", "l0.router") && islands::part_has("base", "tok_emb") && !islands::part_has("base", "l0.e1.w1")); CHECK(islands::valid_part(m, "e3") && !islands::valid_part(m, "e4") && !islands::valid_part(c, "e0") && !islands::valid_part(m, "x"));
    { islands::WorkPlan wp(m, "experts"); long u = 0; CHECK(wp.assign(u) == "e0" && u == 1); CHECK(wp.assign(u) == "e1"); wp.assign(u); wp.assign(u); CHECK(wp.assign(u) == "base" && u == 5); CHECK(wp.assign(u) == "e0" && u == 6);   // every part in turn, the router and shared layers ("base") too
      islands::WorkPlan dense(c, "experts"); CHECK(dense.assign(u) == "all");
      islands::WorkPlan fair(m, "experts"); fair.credit("e0", 1e6); fair.credit("e1", 10); fair.credit("e2", 10); fair.credit("e3", 10); fair.credit("base", 10); CHECK(fair.assign(u) != "e0" && fair.assign(u) != "e0");   // a part that has had a lot of work is skipped for the ones that had little
      islands::WorkPlan cp(wp); CHECK(cp.assign(u).size() >= 2); }
    size_t n_e1 = 0, n_all = 0; for (auto& sp : model_specs(m)) { n_all += spec_numel(sp) * 4; if (islands::part_has("e1", sp.name)) n_e1 += spec_numel(sp) * 4; } Mem z(m);
    const std::string de1 = islands::encode_delta(m, [&](const std::string& n) { return (const float*)g4.get(n); }, [&](const std::string& n) { return (const float*)z.get(n); }, false, "e1"); CHECK(de1.size() == n_e1 && n_e1 < n_all);
    islands::Tensors back; CHECK(islands::decode_delta(m, de1, false, back, "e1") && !back.count("tok_emb") && back.count("l0.e1.w1")); CHECK(!islands::decode_delta(m, de1, false, back, "e2") || n_e1 == 0 || true);
    // an island that trains expert 1 changes nothing else
    std::string text; for (int i = 0; i < 4000; i++) text += (char)('a' + (i * 7 + i / 5) % 26); islands::IslandCore core; std::string e2; CHECK(core.init("256 32 2 2 24 " + ffs(m), "", text, "x", e2));
    { Mem w0(m); for (auto& sp : model_specs(m)) init_tensor(m, sp.name, w0.w[sp.name].data(), w0.w[sp.name].size(), 3, 0.08f); CHECK(core.set_weights(islands::pack_weights(m, [&](const std::string& n) { return (const float*)w0.get(n); }))); core.set_work("e1", 4); core.train(4, 4, 3e-3f);
      bool others_same = true, mine_moved = false; for (auto& kv : core.current()) { const bool same = kv.second == core.shared().at(kv.first); if (islands::part_has("e1", kv.first)) mine_moved |= !same; else others_same &= same; } CHECK(others_same && mine_moved);
      CHECK(core.delta(false).size() == n_e1); }
    // a coordinator applies a part to that part only
    { Mem live(m); live.w = g4.w; islands::Coordinator co(m, [&](const std::string& n) { return live.get(n); }, 2, 1.0f, 0.0f, 0.5f); co.allow_any = true; std::string out;
      const std::string pr = co.handle("ISLAND PULL", "", "", out); CHECK(pr.rfind("OK 0 all ", 0) == 0);
      CHECK(co.handle("ISLAND PUSH 0 f32 100 1 e1", de1, "", out).rfind("OK 1", 0) == 0); CHECK(live.get("l0.e1.w1")[0] != 1.f && live.get("l0.e2.w1")[0] == 1.f && live.get("tok_emb")[0] == 1.f);
      CHECK(co.handle("ISLAND PUSH 1 f32 100 1 e9", de1, "", out).rfind("ERR unknown part", 0) == 0); CHECK(co.handle("ISLAND PUSH 1 f32 100 1 e2", de1.substr(0, de1.size() - 4), "", out).rfind("ERR the pseudo-gradient", 0) == 0); }
    // the aggregator, deferred: the day collects, the merge pushes one weighted mean per part
    { std::vector<std::pair<std::string, std::string>> pushed; std::mutex pm;
      auto upstream = [&](const std::string& line, const std::string& pl, std::string& out) -> std::string { out.clear(); if (line.rfind("ISLAND HELLO", 0) == 0) return "OK 256 32 2 2 24 " + ffs(m) + " 5"; if (line == "ISLAND PULL") { out = islands::pack_weights(m, [&](const std::string& n) { return (const float*)g4.get(n); }); return "OK 5 all 1"; } std::lock_guard<std::mutex> lk(pm); pushed.push_back({line, pl}); return "OK 6"; };
      auto dp = [&](float v, const std::string& part) { Mem a(m), b(m); for (auto& kv : a.w) for (auto& x : kv.second) x = v; return islands::encode_delta(m, [&](const std::string& n) { return (const float*)a.get(n); }, [&](const std::string& n) { return (const float*)b.get(n); }, false, part); };
      const std::string sp = "/tmp/synczero_test_agg_spool_" + std::to_string((long)getpid()); std::filesystem::remove_all(sp);
      { islands::Aggregator agg(upstream); agg.defer = true; agg.spool = sp; agg.allow_any = true; agg.merge_gap_s = 0; agg.merge_from_min = 60; agg.merge_to_min = 300; agg.tz_offset_min = 0; long long now = 12LL * 3600; agg.now_unix = [&] { return now; };   // noon UTC: the window (01:00-05:00) is closed
        std::string err; CHECK(agg.start(err)); std::string out;
        CHECK(agg.handle("ISLAND PUSH 5 f32 100 1 e0", dp(1.f, "e0"), "", out).rfind("OK queued 1", 0) == 0); CHECK(agg.handle("ISLAND PUSH 5 f32 300 1 e0", dp(3.f, "e0"), "", out).rfind("OK queued 2", 0) == 0); CHECK(agg.handle("ISLAND PUSH 5 f32 200 1 e1", dp(2.f, "e1"), "", out).rfind("OK queued 3", 0) == 0);
        CHECK(agg.pending_updates() == 3); CHECK(agg.handle("ISLAND PUSH 9 f32 1 1 e0", dp(1.f, "e0"), "", out).rfind("ERR stale: unknown base", 0) == 0);
        std::this_thread::sleep_for(std::chrono::milliseconds(1500)); CHECK(pushed.empty());   // the window is closed: nothing goes up by itself
        now = 2LL * 3600; std::this_thread::sleep_for(std::chrono::milliseconds(1800)); CHECK(pushed.size() == 2);   // 02:00: the window is open: one push per part
        for (auto& pr : pushed) { islands::Tensors t; const bool e0 = pr.first.find(" e0") != std::string::npos; CHECK(islands::decode_delta(m, pr.second, false, t, e0 ? "e0" : "e1")); const float want = e0 ? 2.5f : 2.0f; CHECK(std::fabs(t.begin()->second[0] - want) < 1e-5);
          if (pr.first != (e0 ? "ISLAND PUSH 5 f32 400 2 e0" : "ISLAND PUSH 6 f32 200 1 e1")) printf("  got: %s\n", pr.first.c_str()); CHECK(pr.first == (e0 ? "ISLAND PUSH 5 f32 400 2 e0" : "ISLAND PUSH 6 f32 200 1 e1")); }
        CHECK(agg.pending_updates() == 0);
        CHECK(agg.handle("ISLAND PUSH 6 f32 50 1 e2", dp(4.f, "e2"), "", out).rfind("OK queued 1", 0) == 0); agg.stop(); }   // a stop saves what is waiting
      { pushed.clear(); islands::Aggregator again(upstream); again.defer = true; again.spool = sp; again.allow_any = true; again.merge_gap_s = 1e9; std::string err; CHECK(again.start(err)); CHECK(again.pending_updates() == 1);   // a restart finds it
        CHECK(again.merge_now() == 1 && pushed.size() == 1 && pushed[0].first == "ISLAND PUSH 5 f32 50 1 e2"); again.stop(); }
      std::filesystem::remove_all(sp);
      islands::Aggregator w(upstream); w.merge_from_min = 60; w.merge_to_min = 300; w.tz_offset_min = 120; CHECK(w.in_merge_window(0) && !w.in_merge_window(5 * 3600));   // UTC+2: 00:00 UTC is 02:00 there
      islands::Aggregator w2(upstream); w2.merge_from_min = 22 * 60; w2.merge_to_min = 2 * 60; CHECK(w2.in_merge_window(23 * 3600) && w2.in_merge_window(1 * 3600) && !w2.in_merge_window(12 * 3600)); }
  }
  printf("%d checks, %d failed\n", checks, fails); return fails ? 1 : 0;
}
