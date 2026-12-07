// Decoder-only transformer, byte-level (vocab 256 by default), with a hand-written
// backward pass. Pre-RMSNorm, learned positions, causal MHA, GELU MLP, untied head.
// Weights are NOT owned: they are resolved by name (from a WeightStore / Cluster),
// so the same code runs on one file or on weights sharded over node folders.
#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <mutex>
#include <sstream>
#include <map>
#include <random>
#include <string>
#include <vector>
#include "activation.hpp"
#include "attention.hpp"
#include "fmath.hpp"
#include "quant.hpp"
#include "gemm.hpp"
#include "prof.hpp"
#include "weight_store.hpp"

namespace swarm {

// arch 0: the original block (learned absolute positions, GELU MLP). arch 1: the Llama-style block (rotary positions inside attention, SwiGLU MLP, no position table).
// The architecture is fixed when a swarm is created (like its width). It travels INSIDE the ff token of every config text ("256" for arch 0 - byte for byte what it always was - and "256+a1" for arch 1),
// so that every place that sends or stores a config carries it without a new field, and a program that does not know arch 1 cannot mistake such a swarm for one of its own (docs/DESIGN.md, "Llama-style blocks").
struct Config {
  int vocab = 256, d = 64, layers = 4, heads = 4, ctx = 64, ff = 256, arch = 0;
  int split = -1;   // transient, only in the configs of a growth step (ffs "s<J>"): the new config was made by splitting expert J (src/grow.hpp); never stored
  int egroup = 0;   // mixture of experts: experts per GROUP SHARD (a shard "l3g1" of its own, placed on any node); 0 = all experts in the block's shard
  int groups() const { return egroup > 0 && experts > 0 ? (experts + egroup - 1) / egroup : 0; }
  int experts = 0, topk = 0;   // mixture of experts (src/moe.hpp, docs/DESIGN.md): every block's MLP is `experts` parallel MLPs of which each token uses the best `topk`; 0 = an ordinary dense MLP
  bool moe() const { return experts > 1; }
  int kvh = 0;   // arch 1: the number of key/value heads (grouped-query attention: each serves heads / kvh query heads); 0 = one per query head (ordinary multi-head attention)
  bool llama() const { return arch == 1; }
  int kv_heads() const { return kvh > 0 ? kvh : heads; }
  int hd() const { return d / heads; }
  int kvd() const { return kv_heads() * hd(); }      // width of the keys (and of the values) of a position
  int qkv_w() const { return d + 2 * kvd(); }        // width of a packed row [q | k | v]
};
inline std::string ffs(const Config& c) { return std::to_string(c.ff) + (c.arch ? "+a" + std::to_string(c.arch) + (c.kvh > 0 && c.kvh != c.heads ? "k" + std::to_string(c.kvh) : "") : "") + (c.moe() ? "x" + std::to_string(c.experts) + "t" + std::to_string(c.topk) + (c.egroup > 0 ? "g" + std::to_string(c.egroup) : "") + (c.split >= 0 ? "s" + std::to_string(c.split) : "") : ""); }
struct FfTok { Config& c; };   // `is >> FfTok{cfg}` reads what ffs() wrote
inline std::istream& operator>>(std::istream& is, FfTok t) {
  std::string w; if (!(is >> w)) return is; t.c.ff = atoi(w.c_str()); t.c.arch = 0; t.c.kvh = 0; t.c.experts = 0; t.c.topk = 0; t.c.egroup = 0; t.c.split = -1; const size_t p = w.find("+a"); if (p != std::string::npos) t.c.arch = atoi(w.c_str() + p + 2);
  const size_t k = w.find('k', p == std::string::npos ? 0 : p); if (k != std::string::npos) t.c.kvh = atoi(w.c_str() + k + 1);
  const size_t x = w.find('x'); if (x != std::string::npos) { t.c.experts = atoi(w.c_str() + x + 1); const size_t tt = w.find('t', x); if (tt != std::string::npos) { t.c.topk = atoi(w.c_str() + tt + 1); const size_t gg = w.find('g', tt); if (gg != std::string::npos) t.c.egroup = atoi(w.c_str() + gg + 1); const size_t ss = w.find('s', tt); if (ss != std::string::npos) t.c.split = atoi(w.c_str() + ss + 1); } } return is;
}

inline std::string lname(int l, const char* s) { return "l" + std::to_string(l) + "." + s; }
inline std::string ename(const Config& c, int l, int e, const char* part) {   // expert e of block l: "l3.e5.w1", or in a group shard "l3g1.e5.w1"
  return (c.egroup > 0 ? "l" + std::to_string(l) + "g" + std::to_string(e / c.egroup) + ".e" : "l" + std::to_string(l) + ".e") + std::to_string(e) + "." + part;
}

inline std::vector<TensorSpec> model_specs(const Config& c) {
  auto u = [](int x) { return (uint32_t)x; };
  std::vector<TensorSpec> s;
  s.push_back({"tok_emb", {u(c.vocab), u(c.d)}});
  if (!c.llama()) s.push_back({"pos_emb", {u(c.ctx), u(c.d)}});   // (arch 1: positions are rotations inside attention, nothing is stored)
  for (int l = 0; l < c.layers; l++) {
    s.push_back({lname(l, "norm1"), {u(c.d)}});
    s.push_back({lname(l, "wqkv"), {u(c.d), u(c.qkv_w())}});
    s.push_back({lname(l, "wo"), {u(c.d), u(c.d)}});
    s.push_back({lname(l, "norm2"), {u(c.d)}});
    if (c.moe()) {   // a router and E experts, each an ordinary MLP
      s.push_back({lname(l, "router"), {u(c.d), u(c.experts)}});
      for (int e = 0; e < c.experts; e++) { s.push_back({ename(c, l, e, "w1"), {u(c.d), u(c.ff)}}); if (c.llama()) s.push_back({ename(c, l, e, "w3"), {u(c.d), u(c.ff)}}); s.push_back({ename(c, l, e, "w2"), {u(c.ff), u(c.d)}}); }
      continue;
    }
    s.push_back({lname(l, "w1"), {u(c.d), u(c.ff)}});   // arch 1: the gate
    if (c.llama()) s.push_back({lname(l, "w3"), {u(c.d), u(c.ff)}});   // arch 1: the up projection (SwiGLU: w2 (silu(x w1) * (x w3)))
    s.push_back({lname(l, "w2"), {u(c.ff), u(c.d)}});
  }
  s.push_back({"final_norm", {u(c.d)}});
  s.push_back({"lm_head", {u(c.d), u(c.vocab)}});
  return s;
}
inline size_t spec_numel(const TensorSpec& s) { size_t n = 1; for (auto x : s.shape) n *= x; return n; }
inline size_t count_params(const Config& c) { size_t n = 0; for (auto& s : model_specs(c)) n += spec_numel(s); return n; }

// ---- kernels -------------------------------------------------------------
// C[M,N] (+)= A[M,K] @ B[N,K]^T   (B read in place, no transposed copy)
inline void mm_nt(const float* A, const float* B, float* C, int M, int N, int K, bool acc = false) { sgemm_ex(pool(), A, false, B, true, C, M, N, K, acc); }
// C[M,N] (+)= A[K,M]^T @ B[K,N]
inline void mm_tn(const float* A, const float* B, float* C, int M, int N, int K, bool acc = false) { sgemm_ex(pool(), A, true, B, false, C, M, N, K, acc); }
[[gnu::noinline]] inline void rms_fwd(const float* x, const float* g, float* y, float* r, int T, int d) {
  for_blocks((size_t)T, 16, (double)T * d >= 32768, [&](size_t lo, size_t hi) {   // rows are independent
    for (size_t t = lo; t < hi; t++) {
      const float s = fm::sumsq16(x + t * d, d);   // 16 lane sums, then a fixed tree (fmath.hpp): the same bits on every machine
      float rr = 1.f / std::sqrt(s / d + 1e-5f); r[t] = rr;
      for (int j = 0; j < d; j++) y[t * d + j] = x[t * d + j] * rr * g[j];
    }
  });
}
// dx += ..., dg += ... . Rows are independent for dx; dg[j] is a sum over rows in ascending order, split over columns so that order is kept.
[[gnu::noinline]] inline void rms_bwd(const float* x, const float* g, const float* r, const float* dy, float* dx, float* dg, int T, int d) {
  const bool big = (double)T * d >= 32768;
  for_blocks((size_t)T, 16, big, [&](size_t lo, size_t hi) {
    for (size_t t = lo; t < hi; t++) {
      const float rr = r[t]; const float *xr = x + t * d, *dyr = dy + t * d;
      float dot = fm::dot_terms(d, [&](int j) { return dyr[j] * g[j]; }, [&](int j) { return xr[j] * rr; });
      dot /= d;
      for (int j = 0; j < d; j++) { float xh = x[t * d + j] * rr; dx[t * d + j] += rr * (dy[t * d + j] * g[j] - xh * dot); }
    }
  });
  for_blocks((size_t)d, 64, big, [&](size_t lo, size_t hi) {
    for (int t = 0; t < T; t++) { const float rr = r[t]; for (size_t j = lo; j < hi; j++) dg[j] += dy[(size_t)t * d + j] * (x[(size_t)t * d + j] * rr); }
  });
}
inline float gelu(float x) { return act::gelu1(x); }
inline float gelu_grad(float x) { return act::gelu_grad1(x); }

// ---- arch 1 pieces ---------------------------------------------------------------------------------------------------------------------------------------
// Rotary positions (RoPE): inside a head, element j and element j + hd/2 form a pair that is rotated by the angle pos * base^(-2j/hd) (base 10000); q and k are rotated before attention (the KV cache holds rotated keys),
// so a score depends on the DISTANCE of the two positions. The angles must be the same bits on every machine: the table is made with +, *, / on doubles only (no libm sin/cos: its results differ between libraries).
inline void sincos_portable(double a, double& sn, double& cs) {   // a: any angle up to a few thousand radians
  const double pio2_hi = 1.5707963267341256e+00, pio2_lo = 6.0771005065061922e-11;   // pi/2 in two parts: k * pio2_hi is exact for the k used here
  double k = std::floor(a / (pio2_hi + pio2_lo) + 0.5); double r = (a - k * pio2_hi) - k * pio2_lo; const int q = (int)(((long long)k % 4 + 4) % 4);
  const double r2 = r * r; double s = r, c = 1.0, ts = r, tc = 1.0;
  for (int i = 1; i <= 9; i++) { tc = -tc * r2 / ((2.0 * i - 1) * (2.0 * i)); ts = -ts * r2 / ((2.0 * i) * (2.0 * i + 1)); c += tc; s += ts; }
  switch (q) { case 0: sn = s; cs = c; break; case 1: sn = c; cs = -s; break; case 2: sn = -s; cs = -c; break; default: sn = -c; cs = s; break; }
}
struct RopeTable { int hd = 0, n = 0; std::vector<float> cs, sn; };   // [pos][hd/2]
inline const RopeTable& rope_table(int hd, int n) {   // a table for at least n positions (grown when asked for more; old ones stay valid: tables are never freed)
  static std::mutex mu; static std::map<std::pair<int, int>, std::unique_ptr<RopeTable>> tabs; std::lock_guard<std::mutex> lk(mu);
  const int need = std::max(n, 16); int cap = 16; while (cap < need) cap *= 2;
  auto& t = tabs[{hd, cap}]; if (t) return *t;
  t = std::make_unique<RopeTable>(); t->hd = hd; t->n = cap; const int half = hd / 2; t->cs.resize((size_t)cap * half); t->sn.resize((size_t)cap * half);
  std::vector<double> th(half);   // base^(-2j/hd) = exp(-(2j/hd) ln base), with the swarm's own exp and log
  for (int j = 0; j < half; j++) th[j] = (double)fm::exp((float)(-(2.0 * j / hd) * (double)fm::log(10000.f)));
  for (int p = 0; p < cap; p++) for (int j = 0; j < half; j++) { double sn, cs; sincos_portable((double)p * th[j], sn, cs); t->cs[(size_t)p * half + j] = (float)cs; t->sn[(size_t)p * half + j] = (float)sn; }
  return *t;
}
// Rotates q and k (the first 2d floats) of one packed qkv row [q | k | v] (v is not touched) at position pos; inverse = the transposed rotation (backward).
inline void rope_row(float* row, int H, int KH, int hd, int d, const RopeTable& t, int pos, bool inverse) {   // H query heads at 0, KH key heads at d
  const int half = hd / 2; const float* cs = &t.cs[(size_t)pos * half]; const float* sn = &t.sn[(size_t)pos * half];
  for (int part = 0; part < 2; part++) for (int h = 0; h < (part ? KH : H); h++) {
    float* x = row + (size_t)part * d + h * hd;
    for (int j = 0; j < half; j++) { const float c = cs[j], s = inverse ? -sn[j] : sn[j], a = x[j], b = x[j + half]; const float p1 = a * c, p2 = b * s, p3 = b * c, p4 = a * s; x[j] = p1 - p2; x[j + half] = p3 + p4; }
  }
}
// SwiGLU: out = silu(g) * u, silu(x) = x / (1 + exp(-x)).
inline float silu1(float x) { return x / (1.f + fm::exp(-x)); }
inline float silu_grad1(float x) { const float s = 1.f / (1.f + fm::exp(-x)); return s * (1.f + x * (1.f - s)); }

struct QW { const int8_t* q = nullptr; const float* s = nullptr; };   // an int8 matrix (src/quant.hpp) and its column scales
// The weights of one block. For a serving copy in int8 the five matrices are in qwqkv .. qw2 (their float pointers are null); the norms are always float.
struct LayerW { const float *norm1, *wqkv, *wo, *norm2, *w1, *w2, *w3 = nullptr; QW qwqkv, qwo, qw1, qw3, qw2; const float* router = nullptr; std::vector<const float*> ew1, ew2, ew3; std::vector<QW> eq1, eq2, eq3; int layer = 0;   // (layer: the block's index, for the experts' load counters) (mixture of experts: the router (always float32) and the experts' matrices - float32, or int8 in a serving copy (then the float pointer is null); w1 / w2 / w3 are null)
   bool is_q8() const { return qwqkv.q != nullptr; } };
// y[M][N] = x[M][K] w[K][N] with float weights (the production kernel) or with int8 ones; either way one fma chain per output.
inline void gemm_w(const float* x, const float* w, const QW& q, float* y, int M, int N, int K) { if (q.q) q8::gemm(x, M, K, N, q.q, q.s, y); else sgemm(x, w, y, M, N, K); }

// Attention of ONE query row at position p over keys/values 0..p of one head. K/V point at the head
// slice of position 0 with row strides kst/vst (floats) - so the same code serves the packed qkv
// activations (training / full forward) and the separate KV cache. pr[0..p] gets the probabilities
// (backward needs them); o[0..hd) must be zero on entry. One noinline copy => identical bits everywhere.
[[gnu::noinline]] inline void attend_row(const float* q, const float* K, size_t kst, const float* V, size_t vst, int p, int hd, float sc, float* pr, float* o) {
  float mx = -1e30f;
  for (int u = 0; u <= p; u++) { pr[u] = fm::dot16(q, K + (size_t)u * kst, hd) * sc; mx = std::max(mx, pr[u]); }   // q.k: 16 lane sums + a fixed tree
  for (int u = 0; u <= p; u++) pr[u] = fm::exp(pr[u] - mx);
  float sum = 0; for (int u = 0; u <= p; u++) sum += pr[u];                                                         // ONE order: ascending
  for (int u = 0; u <= p; u++) {
    pr[u] /= sum;
    const float* v = V + (size_t)u * vst;
    for (int j = 0; j < hd; j++) o[j] = fm::fma(pr[u], v[j], o[j]);                                                 // an fma chain over u, per output element
  }
}
struct LayerG { float *norm1, *wqkv, *wo, *norm2, *w1, *w2, *w3 = nullptr; float* router = nullptr; std::vector<float*> ew1, ew2, ew3; };   // gradient buffers of one block (same shapes as LayerW)
// ---- mixture of experts (docs/DESIGN.md, "Mixture of experts") ---------------------------------------------------------------------------------------------------------------------------------
// The topk best experts of one token and their gates: softmax over the chosen logits. Deterministic: on equal logits the lower index wins.
inline void moe_route(const float* logits, int E, int k, int* idx, float* gate) {
  std::vector<char> used((size_t)E, 0);
  for (int j = 0; j < k; j++) { int b = -1; for (int e = 0; e < E; e++) if (!used[e] && (b < 0 || logits[e] > logits[b])) b = e; used[b] = 1; idx[j] = b; }
  float mx = logits[idx[0]]; for (int j = 1; j < k; j++) mx = std::max(mx, logits[idx[j]]);
  float sum = 0; for (int j = 0; j < k; j++) { gate[j] = fm::exp(logits[idx[j]] - mx); sum += gate[j]; }   // (ascending: one order)
  for (int j = 0; j < k; j++) gate[j] /= sum;
}
inline float g_moe_aux = 0.01f;   // weight of the load-balancing term (Switch Transformer): E * sum_e f_e P_e, f = share of the token slots routed to expert e, P = mean router probability of e
// How many token slots every expert of every block has taken since this program started (training and serving): what the owner looks at to see whether the router keeps the experts balanced (`ctl experts`).
struct MoeStats { std::mutex mu; std::map<int, std::vector<uint64_t>> slots; };
inline MoeStats& moe_stats() { static MoeStats s; return s; }
// ALLOWED EXPERTS: a mask on the router (thread-local, set for the duration of one computation): a masked expert is never chosen - its logit is -infinity - as if the model had fewer experts. Used while training (EXPERT DROPOUT: so that a model
// copes when an expert is missing) and while serving (a request that needs only some experts: the nodes that hold the others are not asked). The mask is ignored unless it leaves at least topk experts.
inline const std::vector<char>*& moe_allow() { static thread_local const std::vector<char>* m = nullptr; return m; }
struct MoeAllowScope { const std::vector<char>* prev; explicit MoeAllowScope(const std::vector<char>* m) : prev(moe_allow()) { moe_allow() = m; } ~MoeAllowScope() { moe_allow() = prev; } };
// A tap on the router (the expert profile, src/expert_profile.hpp): called with the block, the number of rows and the routing of them after every router decision. Null (the normal case): nothing happens.
inline std::function<void(int layer, int rows, const std::vector<int>& idx, int topk)>*& moe_tap() { static std::function<void(int, int, const std::vector<int>&, int)>* t = nullptr; return t; }
// What the backward pass needs from the forward pass of the experts of one block (one sequence). Rows of the block's input are routed; each expert computes the rows that chose it, as ONE matrix product.
struct MoeAct { std::vector<float> logits, gate; std::vector<int> idx, pos; std::vector<std::vector<int>> rows, eslot; std::vector<std::vector<float>> X, h1, h3, a, Y, egate; };
struct LayerAct { std::vector<float> xin, xn1, r1, qkv, pr, o, x1, xn2, r2, h1, a, h3; MoeAct moe; };   // h3: arch 1 only (the up projection)
struct KVLayer { std::vector<float> k, v; int len = 0; };   // keys/values of one layer: [ctx][d], `len` positions valid
struct KVState { std::vector<KVLayer> layers; void reset(const Config& c) { layers.assign(c.layers, KVLayer{}); } };

// The routing of R rows is in m.idx / m.gate [R][topk]: derive what the experts need (which rows each expert takes, with which gate and in which slot).
inline void moe_rows_from(const Config& c, int R, MoeAct& m) {
  const int E = c.experts, K = c.topk; m.pos.resize((size_t)R * K); m.rows.assign(E, {}); m.eslot.assign(E, {}); m.egate.assign(E, {});
  for (int j = 0; j < K; j++) for (int r = 0; r < R; r++) { const int e = m.idx[(size_t)r * K + j]; m.pos[(size_t)r * K + j] = (int)m.rows[e].size(); m.rows[e].push_back(r); m.eslot[e].push_back(j); m.egate[e].push_back(m.gate[(size_t)r * K + j]); }
}
// The FRONT of an expert block: the router's logits for R rows xn2 [R][d], the experts and gates each row chose.
inline void moe_front(const Config& c, const LayerW& w, const float* xn2, int R, MoeAct& m) {
  const int d = c.d, E = c.experts, K = c.topk;
  m.logits.resize((size_t)R * E); sgemm(xn2, w.router, m.logits.data(), R, E, d);
  if (const std::vector<char>* al = moe_allow()) { int n = 0; for (int e = 0; e < E && e < (int)al->size(); e++) n += (*al)[e] ? 1 : 0; if ((int)al->size() == E && n >= K) for (int r = 0; r < R; r++) for (int e = 0; e < E; e++) if (!(*al)[e]) m.logits[(size_t)r * E + e] = -1e30f; }
  m.idx.resize((size_t)R * K); m.gate.resize((size_t)R * K);
  for (int r = 0; r < R; r++) moe_route(&m.logits[(size_t)r * E], E, K, &m.idx[(size_t)r * K], &m.gate[(size_t)r * K]);
  moe_rows_from(c, R, m);
  if (moe_tap()) (*moe_tap())(w.layer, R, m.idx, K);
  { MoeStats& st = moe_stats(); std::lock_guard<std::mutex> lk(st.mu); auto& v = st.slots[w.layer]; if ((int)v.size() < E) v.resize(E, 0); for (int e = 0; e < E; e++) v[e] += m.rows[e].size(); }
}
// Experts [e0, e1) compute the rows that chose them (ONE matrix product each) and add gate * output into out [R][d] - in ascending expert order, so a row's sum is one fixed chain whatever the experts are split
// into (all in one process, or in group shards on other nodes that pass `out` on). A row's value does not depend on which other rows were routed with it (the gemm contract).
inline void moe_experts_forward(const Config& c, const LayerW& w, int e0, int e1, const float* xn2, int R, MoeAct& m, float* out) {
  const int d = c.d, ff = c.ff, E = c.experts; (void)R;
  m.X.resize(E); m.h1.resize(E); m.h3.resize(E); m.a.resize(E); m.Y.resize(E);
  for (int e = e0; e < e1; e++) {
    const size_t n = m.rows[e].size(); if (!n) continue;
    m.X[e].resize(n * d); for (size_t i = 0; i < n; i++) memcpy(&m.X[e][i * d], xn2 + (size_t)m.rows[e][i] * d, d * sizeof(float));
    m.h1[e].resize(n * ff); m.a[e].resize(n * ff); gemm_w(m.X[e].data(), w.ew1[e], w.eq1.empty() ? QW{} : w.eq1[e], m.h1[e].data(), (int)n, ff, d);
    if (c.llama()) { m.h3[e].resize(n * ff); gemm_w(m.X[e].data(), w.ew3[e], w.eq3.empty() ? QW{} : w.eq3[e], m.h3[e].data(), (int)n, ff, d); for (size_t i = 0; i < n * ff; i++) m.a[e][i] = silu1(m.h1[e][i]) * m.h3[e][i]; }
    else act::gelu_forward(m.h1[e].data(), m.a[e].data(), n * ff);
    m.Y[e].resize(n * d); gemm_w(m.a[e].data(), w.ew2[e], w.eq2.empty() ? QW{} : w.eq2[e], m.Y[e].data(), (int)n, d, ff);
    for (size_t i = 0; i < n; i++) { float* o = out + (size_t)m.rows[e][i] * d; const float g = m.egate[e][i]; const float* y = &m.Y[e][i * d]; for (int q = 0; q < d; q++) o[q] = fm::fma(g, y[q], o[q]); }
  }
}
// out[R][d] = the whole mixture (front + every expert), for one process that holds all of them.
inline void moe_mlp_forward(const Config& c, const LayerW& w, const float* xn2, int R, float* out, MoeAct& m) {
  std::fill(out, out + (size_t)R * c.d, 0.f); moe_front(c, w, xn2, R, m); moe_experts_forward(c, w, 0, c.experts, xn2, R, m, out);
}
// What flows backwards through the experts of a block: dy [R][d] (the gradient of the block's output; it also flows past the experts on the residual path), the gradient of the experts' input summed so
// far (dxn2) and of the gates (dgate [R][topk], filled by the expert that took that slot).
struct MoeBack { std::vector<float> dy, dxn2, dgate; };
// Experts [e1-1 .. e0] (DESCENDING: the order a chain of group shards visits them backwards) compute their gradients from b.dy; their input gradients are added into b.dxn2, their gates' into b.dgate.
// Needs the forward state of these experts in m (the hop that runs this has just recomputed it).
inline void moe_experts_backward(const Config& c, const LayerW& w, const LayerG& g, int e0, int e1, const MoeAct& m, MoeBack& b, int R) {
  const int d = c.d, ff = c.ff, K = c.topk; (void)R;
  std::vector<float> dY, dA, d3, dX;
  for (int e = e1 - 1; e >= e0; e--) {
    const size_t n = m.rows[e].size(); if (!n) continue;
    dY.resize(n * d);
    for (size_t i = 0; i < n; i++) {
      const size_t r = (size_t)m.rows[e][i]; const float* dyr = &b.dy[r * d]; const float* y = &m.Y[e][i * d]; float s = 0; for (int q = 0; q < d; q++) s = fm::fma(dyr[q], y[q], s);
      b.dgate[r * K + m.eslot[e][i]] = s; for (int q = 0; q < d; q++) dY[i * d + q] = m.egate[e][i] * dyr[q];
    }
    mm_tn(m.a[e].data(), dY.data(), g.ew2[e], ff, d, (int)n, true);
    dA.resize(n * ff); mm_nt(dY.data(), w.ew2[e], dA.data(), (int)n, ff, d); dX.resize(n * d);
    if (c.llama()) {
      d3.resize(n * ff); for (size_t i = 0; i < n * ff; i++) { const float da_i = dA[i]; d3[i] = da_i * silu1(m.h1[e][i]); dA[i] = da_i * m.h3[e][i] * silu_grad1(m.h1[e][i]); }
      mm_tn(m.X[e].data(), dA.data(), g.ew1[e], d, ff, (int)n, true); mm_tn(m.X[e].data(), d3.data(), g.ew3[e], d, ff, (int)n, true);
      mm_nt(dA.data(), w.ew1[e], dX.data(), (int)n, d, ff); mm_nt(d3.data(), w.ew3[e], dX.data(), (int)n, d, ff, true);
    } else {
      act::gelu_backward(m.h1[e].data(), dA.data(), n * ff);
      mm_tn(m.X[e].data(), dA.data(), g.ew1[e], d, ff, (int)n, true); mm_nt(dA.data(), w.ew1[e], dX.data(), (int)n, d, ff);
    }
    for (size_t i = 0; i < n; i++) { float* o = &b.dxn2[(size_t)m.rows[e][i] * d]; for (int q = 0; q < d; q++) o[q] += dX[i * d + q]; }
  }
}
// The router's backward: the gradient of its logits (through the chosen gates, from b.dgate, and through the balancing term when scale > 0 - at the loss gradient's scale, so that distributed and
// single-process training agree), its own gradient, and its part of the input gradient (added into b.dxn2 last).
inline void moe_router_backward(const Config& c, const LayerW& w, const LayerG& g, const MoeAct& m, const float* xn2, MoeBack& b, int R, float scale) {
  const int d = c.d, E = c.experts, K = c.topk;
  std::vector<float> dl((size_t)R * E, 0.f);
  for (int r = 0; r < R; r++) { float sg = 0; for (int j = 0; j < K; j++) sg += m.gate[(size_t)r * K + j] * b.dgate[(size_t)r * K + j]; for (int j = 0; j < K; j++) dl[(size_t)r * E + m.idx[(size_t)r * K + j]] += m.gate[(size_t)r * K + j] * (b.dgate[(size_t)r * K + j] - sg); }
  if (scale > 0 && g_moe_aux > 0) {   // d/dlogit_rl of the balancing term = coef * p_rl * (f_l - sum_e f_e p_re)
    std::vector<float> f((size_t)E, 0.f); for (int e = 0; e < E; e++) f[e] = (float)m.rows[e].size() / (float)((size_t)R * K);
    const float coef = g_moe_aux * (float)E / (float)R * scale; std::vector<float> p((size_t)E);
    for (int r = 0; r < R; r++) {
      const float* lg = &m.logits[(size_t)r * E]; float mx = lg[0]; for (int e = 1; e < E; e++) mx = std::max(mx, lg[e]); float sum = 0; for (int e = 0; e < E; e++) { p[e] = fm::exp(lg[e] - mx); sum += p[e]; } for (int e = 0; e < E; e++) p[e] /= sum;
      float fp = 0; for (int e = 0; e < E; e++) fp += f[e] * p[e]; for (int l = 0; l < E; l++) dl[(size_t)r * E + l] += coef * p[l] * (f[l] - fp);
    }
  }
  mm_tn(xn2, dl.data(), g.router, d, E, R, true); mm_nt(dl.data(), w.router, b.dxn2.data(), R, d, E, true);
}
// The whole mixture backward for one process that holds every expert: dy -> dxn2.
inline void moe_mlp_backward(const Config& c, const LayerW& w, const LayerG& g, const MoeAct& m, const float* xn2, const float* dy, int R, float* dxn2, float scale) {
  MoeBack b; b.dy.assign(dy, dy + (size_t)R * c.d); b.dxn2.assign((size_t)R * c.d, 0.f); b.dgate.assign((size_t)R * c.topk, 0.f);
  moe_experts_backward(c, w, g, 0, c.experts, m, b, R); moe_router_backward(c, w, g, m, xn2, b, R, scale); memcpy(dxn2, b.dxn2.data(), (size_t)R * c.d * sizeof(float));
}

// ---- the experts of a block in GROUP SHARDS (Config::egroup > 0) -----------------------------------------------------------------------------------------------------------------------------
// The block's shard ("l3": attention, norms, router) runs its front and hands the next hop an open RECORD per row, [x1 | xn2 | partial | idx | gate] (3 d + 2 topk floats; idx as int bits): the stream after the
// attention, the input of the experts, what the experts have added so far, and the routing. Each group shard ("l3g0", "l3g1", ...) adds its experts' part into `partial`; the LAST group closes the block:
// x = x1 + partial. Backwards the record is [dy | dxn2 so far | dgate] (2 d + topk): the groups run in reverse and the block's shard finishes with the router.
inline int moe_fw(const Config& c) { return 3 * c.d + 2 * c.topk; }
inline int moe_bw(const Config& c) { return 2 * c.d + c.topk; }
inline bool block_is_front(const Config& c, const std::string& n) { return c.moe() && c.egroup > 0 && n.size() > 1 && n[0] == 'l' && isdigit((unsigned char)n[1]) && n.find('g') == std::string::npos; }   // "l3" of a swarm with group shards
inline bool shard_is_group(const std::string& n) { return n.size() > 3 && n[0] == 'l' && isdigit((unsigned char)n[1]) && n.find('g') != std::string::npos; }   // "l3g1"
inline void shard_group(const std::string& n, int& l, int& g) { l = atoi(n.c_str() + 1); g = atoi(n.c_str() + n.find('g') + 1); }
inline void moe_pack(const Config& c, const float* x1, const float* xn2, const float* partial, const MoeAct& m, int R, float* rec) {
  const int d = c.d, K = c.topk, W = moe_fw(c);
  for (int r = 0; r < R; r++) { float* o = rec + (size_t)r * W; memcpy(o, x1 + (size_t)r * d, d * 4); memcpy(o + d, xn2 + (size_t)r * d, d * 4); memcpy(o + 2 * d, partial + (size_t)r * d, d * 4); memcpy(o + 3 * d, &m.idx[(size_t)r * K], K * 4); memcpy(o + 3 * d + K, &m.gate[(size_t)r * K], K * 4); }
}
// One group shard's forward on a record (in place): its experts [e0, e1) add into the record's partial; the last group of the block turns the record into the closed stream x_out [R][d] (otherwise xout is not touched).
inline void moe_group_forward(const Config& c, const LayerW& w, int e0, int e1, float* rec, int R, MoeAct& m, std::vector<float>& xn2, bool last, float* xout) {
  const int d = c.d, K = c.topk, W = moe_fw(c); std::vector<float> partial((size_t)R * d); xn2.resize((size_t)R * d); m.idx.resize((size_t)R * K); m.gate.resize((size_t)R * K);
  for (int r = 0; r < R; r++) { const float* i = rec + (size_t)r * W; memcpy(&xn2[(size_t)r * d], i + d, d * 4); memcpy(&partial[(size_t)r * d], i + 2 * d, d * 4); memcpy(&m.idx[(size_t)r * K], i + 3 * d, K * 4); memcpy(&m.gate[(size_t)r * K], i + 3 * d + K, K * 4); }
  moe_rows_from(c, R, m); moe_experts_forward(c, w, e0, e1, xn2.data(), R, m, partial.data());
  for (int r = 0; r < R; r++) { float* i = rec + (size_t)r * W; memcpy(i + 2 * d, &partial[(size_t)r * d], d * 4); if (last) for (int q = 0; q < d; q++) xout[(size_t)r * d + q] = i[q] + partial[(size_t)r * d + q]; }
}
// FAN-OUT (serving): the groups of a block need not run one after the other. Each group's node computes only its experts' outputs from the record (moe_group_ys: the outputs of experts [e0, e1) for the rows
// that chose them, concatenated in ascending expert order, rows in the order moe_rows_from lists them), and whoever holds the record adds them in the fixed expert order (moe_fanout_combine): the same fma
// chain per row as the sequential chain of hops, so the same bits - however many nodes took part.
inline void moe_group_ys(const Config& c, const LayerW& w, int e0, int e1, const float* rec, int R, std::vector<float>& ys) {
  const int d = c.d, K = c.topk, W = moe_fw(c); MoeAct m; std::vector<float> xn2((size_t)R * d), unused((size_t)R * d, 0.f); m.idx.resize((size_t)R * K); m.gate.resize((size_t)R * K);
  for (int r = 0; r < R; r++) { const float* i = rec + (size_t)r * W; memcpy(&xn2[(size_t)r * d], i + d, d * 4); memcpy(&m.idx[(size_t)r * K], i + 3 * d, K * 4); memcpy(&m.gate[(size_t)r * K], i + 3 * d + K, K * 4); }
  moe_rows_from(c, R, m); moe_experts_forward(c, w, e0, e1, xn2.data(), R, m, unused.data());   // (the sum into `unused` is not used: only m.Y)
  ys.clear(); for (int e = e0; e < e1; e++) ys.insert(ys.end(), m.Y[e].begin(), m.Y[e].begin() + (long)m.rows[e].size() * d);
}
struct MoePart { int e0, e1; const float* ys; };
inline void moe_fanout_combine(const Config& c, const float* rec, int R, const std::vector<MoePart>& parts, float* xout) {
  const int d = c.d, K = c.topk, W = moe_fw(c); MoeAct m; std::vector<float> partial((size_t)R * d); m.idx.resize((size_t)R * K); m.gate.resize((size_t)R * K);
  for (int r = 0; r < R; r++) { const float* i = rec + (size_t)r * W; memcpy(&partial[(size_t)r * d], i + 2 * d, d * 4); memcpy(&m.idx[(size_t)r * K], i + 3 * d, K * 4); memcpy(&m.gate[(size_t)r * K], i + 3 * d + K, K * 4); }
  moe_rows_from(c, R, m);
  for (auto& pt : parts) { const float* y = pt.ys; for (int e = pt.e0; e < pt.e1; e++) { const size_t n = m.rows[e].size();
    for (size_t i = 0; i < n; i++) { float* o = &partial[(size_t)m.rows[e][i] * d]; const float g = m.egate[e][i]; for (int q = 0; q < d; q++) o[q] = fm::fma(g, y[i * d + q], o[q]); } y += n * d; } }
  for (int r = 0; r < R; r++) for (int q = 0; q < d; q++) xout[(size_t)r * d + q] = rec[(size_t)r * W + q] + partial[(size_t)r * d + q];
}
inline void moe_back_pack(const Config& c, const MoeBack& b, int R, float* rec) { const int d = c.d, K = c.topk, W = moe_bw(c); for (int r = 0; r < R; r++) { float* o = rec + (size_t)r * W; memcpy(o, &b.dy[(size_t)r * d], d * 4); memcpy(o + d, &b.dxn2[(size_t)r * d], d * 4); memcpy(o + 2 * d, &b.dgate[(size_t)r * K], K * 4); } }
inline void moe_back_unpack(const Config& c, const float* rec, int R, MoeBack& b) { const int d = c.d, K = c.topk, W = moe_bw(c); b.dy.resize((size_t)R * d); b.dxn2.resize((size_t)R * d); b.dgate.resize((size_t)R * K); for (int r = 0; r < R; r++) { const float* o = rec + (size_t)r * W; memcpy(&b.dy[(size_t)r * d], o, d * 4); memcpy(&b.dxn2[(size_t)r * d], o + d, d * 4); memcpy(&b.dgate[(size_t)r * K], o + 2 * d, K * 4); } }
// The gradient state that enters the LAST group of a block (or the whole block in one process): dy = the block output's gradient, nothing else yet.
inline void moe_back_start(const Config& c, const float* dx, int R, MoeBack& b) { b.dy.assign(dx, dx + (size_t)R * c.d); b.dxn2.assign((size_t)R * c.d, 0.f); b.dgate.assign((size_t)R * c.topk, 0.f); }

// One transformer block, in place on x[T,d]; fills `a` with what backward needs. Used by the
// local model AND by workers running a layer shard. noinline: keeps one copy of the float
// reductions so every caller (any process) computes bit-identical results.
[[gnu::noinline]] inline void layer_forward(const Config& c, const LayerW& w, float* x, int T, LayerAct& a, bool front_only = false) {   // front_only (experts in group shards): stop after the router; x is not changed, a.x1 / a.xn2 / a.moe hold what the next hops need
  const int d = c.d, H = c.heads, hd = d / H, ff = c.ff, KH = c.kv_heads(), G = H / KH, kvd = c.kvd(), qs = c.qkv_w();
  const float sc = 1.f / std::sqrt((float)hd);
  // Per-thread scratch (fresh big allocations page-fault). NEVER name a thread_local inside a lambda the pool runs: other threads would see THEIR copy. Use the pointer.
  prof::Lap lap; thread_local std::vector<float> tmp_buf; tmp_buf.resize((size_t)T * d); float* const tmp = tmp_buf.data();
  a.xin.assign(x, x + (size_t)T * d); a.xn1.resize((size_t)T * d); a.r1.resize(T); a.qkv.resize((size_t)T * qs);
  a.pr.resize((size_t)H * T * T); a.o.assign((size_t)T * d, 0.f);   // pr: only u <= t of each row is ever written or read
  lap("f.alloc+copy");
  rms_fwd(x, w.norm1, a.xn1.data(), a.r1.data(), T, d); lap("f.rms");
  gemm_w(a.xn1.data(), w.wqkv, w.qwqkv, a.qkv.data(), T, qs, d); lap("f.gemm qkv");
  if (c.llama()) { const RopeTable& rt = rope_table(hd, c.ctx); float* q = a.qkv.data(); for_blocks((size_t)T, 16, (double)T * d >= 32768, [&](size_t lo, size_t hi) { for (size_t t = lo; t < hi; t++) rope_row(q + t * qs, H, KH, hd, d, rt, (int)t, false); }); lap("f.rope"); }
  // tasks = (head, block of 16 query rows), latest rows first (they cost the most); rows are independent, so the bits do not depend on the split
  const int RB = 16; const long nrb = (T + RB - 1) / RB;
  auto rows = [&](long i) {
    const int h = (int)(i / nrb), r0 = (int)(nrb - 1 - i % nrb) * RB, r1 = std::min(T, r0 + RB);
    for (int t = r0; t < r1; t++)
      attend_row(&a.qkv[(size_t)t * qs + h * hd], &a.qkv[d + (h / G) * hd], qs, &a.qkv[d + kvd + (h / G) * hd], qs, t, hd, sc,
                 &a.pr[((size_t)h * T + t) * T], &a.o[(size_t)t * d + h * hd]);
  };
  if ((double)H * T * T * hd >= 5e5) pool().parallel_for(H * nrb, rows); else for (long i = 0; i < H * nrb; i++) rows(i);
  lap("f.attention");
  gemm_w(a.o.data(), w.wo, w.qwo, tmp, T, d, d); lap("f.gemm wo");
  a.x1.resize((size_t)T * d);
  for_blocks(a.x1.size(), 16384, a.x1.size() >= 65536, [&](size_t lo, size_t hi) { for (size_t i = lo; i < hi; i++) a.x1[i] = x[i] + tmp[i]; });
  a.xn2.resize((size_t)T * d); a.r2.resize(T);
  lap("f.residual");
  rms_fwd(a.x1.data(), w.norm2, a.xn2.data(), a.r2.data(), T, d); lap("f.rms");
  if (c.moe()) { if (front_only) { moe_front(c, w, a.xn2.data(), T, a.moe); lap("f.moe front"); return; } moe_mlp_forward(c, w, a.xn2.data(), T, tmp, a.moe); lap("f.moe"); }
  else {
  a.h1.resize((size_t)T * ff); a.a.resize((size_t)T * ff);
  gemm_w(a.xn2.data(), w.w1, w.qw1, a.h1.data(), T, ff, d); lap("f.gemm w1");
  if (c.llama()) {
    a.h3.resize((size_t)T * ff); gemm_w(a.xn2.data(), w.w3, w.qw3, a.h3.data(), T, ff, d); lap("f.gemm w3");
    const float *g = a.h1.data(), *u = a.h3.data(); float* o = a.a.data();
    for_blocks(a.a.size(), 16384, a.a.size() >= 65536, [&](size_t lo, size_t hi) { for (size_t i = lo; i < hi; i++) o[i] = silu1(g[i]) * u[i]; }); lap("f.swiglu");
  } else { act::gelu_forward(a.h1.data(), a.a.data(), a.a.size()); lap("f.gelu"); }
  gemm_w(a.a.data(), w.w2, w.qw2, tmp, T, d, ff); lap("f.gemm w2");
  }
  for_blocks((size_t)T * d, 16384, (size_t)T * d >= 65536, [&](size_t lo, size_t hi) { for (size_t i = lo; i < hi; i++) x[i] = a.x1[i] + tmp[i]; });
  lap("f.residual");
}

// Same block, but for n NEW rows at positions pos..pos+n-1, attending over the cached rows 0..pos-1
// plus the new ones (which are appended to the cache). Prefill = pos 0, n = prompt; decode = n = 1.
// Row-wise arithmetic is identical to layer_forward, so cached decoding == full recompute bit for bit.
// One sequence's rows inside a batch: n new rows at positions pos..pos+n-1 of this layer's KV cache.
struct SeqRef { int n, pos; KVLayer* kv; };

// The same block for SEVERAL sequences at once (continuous batching). The projections and the MLP run as
// ONE GEMM over all rows - so the layer's weights are read once for every sequence in the batch (decode is
// memory/disk-bandwidth bound: extra rows are nearly free) - while attention stays per sequence over its own
// KV cache. Row-wise arithmetic is unchanged, so results are bit-identical to running sequences one by one.
// Prefill = pos 0, n = prompt; decode = n = 1. Rows of all sequences are stored back to back in x.
[[gnu::noinline]] inline void layer_forward_kv_multi(const Config& c, const LayerW& w, float* x, const std::vector<SeqRef>& seqs, float* front_rec = nullptr) {   // front_rec (experts in group shards): stop after the router and write the open record there (x is not changed)
  const int d = c.d, H = c.heads, hd = d / H, ff = c.ff, S = (int)seqs.size(), KH = c.kv_heads(), G = H / KH, kvd = c.kvd(), qs = c.qkv_w();
  const float sc = 1.f / std::sqrt((float)hd);
  std::vector<int> row0(S + 1, 0); for (int i = 0; i < S; i++) row0[i + 1] = row0[i] + seqs[i].n;
  const int R = row0[S];
  for (auto& sq : seqs) if (sq.kv->k.size() < (size_t)c.ctx * kvd) { sq.kv->k.resize((size_t)c.ctx * kvd); sq.kv->v.resize((size_t)c.ctx * kvd); }
  std::vector<float> xn1((size_t)R * d), r1(R), qkv((size_t)R * qs), o((size_t)R * d, 0.f), tmp((size_t)R * d), x1((size_t)R * d), xn2((size_t)R * d), r2(R), h1((size_t)R * ff);
  rms_fwd(x, w.norm1, xn1.data(), r1.data(), R, d);
  gemm_w(xn1.data(), w.wqkv, w.qwqkv, qkv.data(), R, qs, d);
  if (c.llama()) { const RopeTable& rt = rope_table(hd, c.ctx); for (int i = 0; i < S; i++) for (int t = 0; t < seqs[i].n; t++) rope_row(&qkv[(size_t)(row0[i] + t) * qs], H, KH, hd, d, rt, seqs[i].pos + t, false); }
  for (int i = 0; i < S; i++)
    for (int t = 0; t < seqs[i].n; t++) {
      memcpy(&seqs[i].kv->k[(size_t)(seqs[i].pos + t) * kvd], &qkv[(size_t)(row0[i] + t) * qs + d], kvd * sizeof(float));
      memcpy(&seqs[i].kv->v[(size_t)(seqs[i].pos + t) * kvd], &qkv[(size_t)(row0[i] + t) * qs + d + kvd], kvd * sizeof(float));
    }
  auto task = [&](long id) {
    const int i = (int)(id / H), h = (int)(id % H); const SeqRef& sq = seqs[i];
    std::vector<float> pr(sq.pos + sq.n);
    for (int t = 0; t < sq.n; t++) attend_row(&qkv[(size_t)(row0[i] + t) * qs + h * hd], &sq.kv->k[(h / G) * hd], kvd, &sq.kv->v[(h / G) * hd], kvd, sq.pos + t, hd, sc, pr.data(), &o[(size_t)(row0[i] + t) * d + h * hd]);
  };
  double work = 0; for (auto& sq : seqs) work += (double)H * sq.n * (sq.pos + sq.n) * hd;
  if (work >= 5e5) pool().parallel_for((long)S * H, task); else for (long id = 0; id < (long)S * H; id++) task(id);
  for (auto& sq : seqs) sq.kv->len = sq.pos + sq.n;
  gemm_w(o.data(), w.wo, w.qwo, tmp.data(), R, d, d);
  for (size_t i = 0; i < x1.size(); i++) x1[i] = x[i] + tmp[i];
  rms_fwd(x1.data(), w.norm2, xn2.data(), r2.data(), R, d);
  if (c.moe()) { MoeAct ma; if (front_rec) { moe_front(c, w, xn2.data(), R, ma); std::vector<float> zero((size_t)R * d, 0.f); moe_pack(c, x1.data(), xn2.data(), zero.data(), ma, R, front_rec); return; } moe_mlp_forward(c, w, xn2.data(), R, tmp.data(), ma); }
  else {
  gemm_w(xn2.data(), w.w1, w.qw1, h1.data(), R, ff, d);
  if (c.llama()) { std::vector<float> h3((size_t)R * ff); gemm_w(xn2.data(), w.w3, w.qw3, h3.data(), R, ff, d); for (size_t i = 0; i < h1.size(); i++) h1[i] = silu1(h1[i]) * h3[i]; }
  else act::gelu_forward(h1.data(), h1.data(), h1.size());
  gemm_w(h1.data(), w.w2, w.qw2, tmp.data(), R, d, ff);
  }
  for (size_t i = 0; i < x1.size(); i++) x[i] = x1[i] + tmp[i];
}
// One sequence: n new rows at positions pos.. (decode n=1, prefill pos=0).
inline void layer_forward_kv(const Config& c, const LayerW& w, float* x, int n, int pos, KVLayer& kv, float* front_rec = nullptr) {
  layer_forward_kv_multi(c, w, x, {SeqRef{n, pos, &kv}}, front_rec);
}
[[gnu::noinline]] inline void embed_forward(const Config& c, const float* tok_emb, const float* pos_emb, const int* tok, int T, float* x, int pos0 = 0) {
  for (int t = 0; t < T; t++) for (int j = 0; j < c.d; j++) x[(size_t)t * c.d + j] = pos_emb ? tok_emb[(size_t)tok[t] * c.d + j] + pos_emb[(size_t)(pos0 + t) * c.d + j] : tok_emb[(size_t)tok[t] * c.d + j];
}

// The model sees a WINDOW of the token history; its KV cache covers window[0..have). Position
// embeddings are absolute, so a full window cannot slide: when it would exceed ctx we keep the most
// recent ctx/2 tokens and re-prefill them. Local model and cluster master use this same policy.
struct WindowState { int start = 0, have = 0; bool fresh = true; };
inline void window_advance(WindowState& w, int hist, int ctx) {
  if (w.fresh) { w.start = hist > ctx ? hist - (ctx - ctx / 4) : 0; w.have = 0; w.fresh = false; return; }
  if (hist - w.start > ctx) { w.start = hist - std::max(1, ctx / 2); w.have = 0; }
}
// final norm + output projection for B rows (the last position of each sequence in a batch) -> logits [B, vocab].
inline void head_rows(const Config& c, const float* final_norm, const float* lm_head, const float* x_rows, int B, float* logits, const QW& qh = QW{}) {
  std::vector<float> xf((size_t)B * c.d), r(B);
  rms_fwd(x_rows, final_norm, xf.data(), r.data(), B, c.d);
  gemm_w(xf.data(), lm_head, qh, logits, B, c.vocab, c.d);
}
// ... for ONE position (what generation needs).
inline void head_last(const Config& c, const float* final_norm, const float* lm_head, const float* x_last, float* logits, const QW& qh = QW{}) { head_rows(c, final_norm, lm_head, x_last, 1, logits, qh); }
inline int sample_logits(const std::vector<float>& lg, float temp, int top_k, std::mt19937_64& rng) {
  const int V = (int)lg.size();
  if (temp <= 0) return (int)(std::max_element(lg.begin(), lg.end()) - lg.begin());
  std::vector<int> idx(V); for (int i = 0; i < V; i++) idx[i] = i;
  int k = std::min(top_k > 0 ? top_k : V, V);
  // the k largest, largest first, ties by index: a total order, so every standard library sorts the same way
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
  std::vector<double> w(k); double mx = lg[idx[0]], total = 0;
  for (int i = 0; i < k; i++) { w[i] = (double)fm::exp((float)(((double)lg[idx[i]] - mx) / (double)temp)); total += w[i]; }
  const double u = fm::uniform53(rng) * total; double c = 0;   // (not std::discrete_distribution: its algorithm is the library's own)
  for (int i = 0; i < k; i++) { c += w[i]; if (u < c) return idx[i]; }
  return idx[k - 1];
}

// The weights of experts [e0, e1) of block l (entries outside the range stay null: a group shard holds only its experts). Float, or int8 when getq says so.
template <class F, class Q> inline void moe_experts_w(const Config& c, int l, int e0, int e1, F getf, Q getq, LayerW& w) {
  const int E = c.experts; w.ew1.assign(E, nullptr); w.ew2.assign(E, nullptr); w.ew3.assign(E, nullptr); w.eq1.assign(E, QW{}); w.eq2.assign(E, QW{}); w.eq3.assign(E, QW{});
  auto ex = [&](int e, const char* part, std::vector<const float*>& f, std::vector<QW>& q) { const std::string n = ename(c, l, e, part); const QW t = getq(n); q[e] = t; f[e] = t.q ? nullptr : getf(n); };
  for (int e = e0; e < e1; e++) { ex(e, "w1", w.ew1, w.eq1); ex(e, "w2", w.ew2, w.eq2); if (c.llama()) ex(e, "w3", w.ew3, w.eq3); }
}
// All the weights of block l as ONE process holds them (a mixture's router and every expert, wherever its shard is called).
template <class F> inline LayerW layer_w(const Config& c, int l, F get, bool front = false) {
  const bool mo = c.moe(); LayerW w{get(lname(l, "norm1")), get(lname(l, "wqkv")), get(lname(l, "wo")), get(lname(l, "norm2")), mo ? nullptr : get(lname(l, "w1")), mo ? nullptr : get(lname(l, "w2")), c.llama() && !mo ? get(lname(l, "w3")) : nullptr};
  w.layer = l; if (mo) { w.router = get(lname(l, "router")); if (!front) moe_experts_w(c, l, 0, c.experts, get, [](const std::string&) { return QW{}; }, w); }
  return w;
}
// Like layer_w, for weights that may be int8: getq(name) returns the int8 matrix of that tensor if there is one (then the float pointer stays null). The router stays float32.
template <class F, class Q> inline LayerW layer_wq(const Config& c, int l, F getf, Q getq, bool front = false) {   // front: the experts are in group shards, this shard (attention and router) has none
  LayerW w{getf(lname(l, "norm1")), nullptr, nullptr, getf(lname(l, "norm2")), nullptr, nullptr, nullptr};
  auto one = [&](const char* part, const float*& f, QW& q) { const std::string n = lname(l, part); q = getq(n); f = q.q ? nullptr : getf(n); };
  one("wqkv", w.wqkv, w.qwqkv); one("wo", w.wo, w.qwo); w.layer = l;
  if (c.moe()) { w.router = getf(lname(l, "router")); if (!front) moe_experts_w(c, l, 0, c.experts, getf, getq, w); return w; }
  one("w1", w.w1, w.qw1); one("w2", w.w2, w.qw2); if (c.llama()) one("w3", w.w3, w.qw3);
  return w;
}
// The experts of group shard "l<l>g<g>": a LayerW with only those experts set.
template <class F, class Q> inline LayerW layer_wg(const Config& c, int l, int g, F getf, Q getq) { LayerW w{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr}; w.layer = l; moe_experts_w(c, l, g * c.egroup, std::min(c.experts, (g + 1) * c.egroup), getf, getq, w); return w; }
template <class F> inline LayerG layer_g(const Config& c, int l, F get, bool front = false) {
  const bool mo = c.moe(); LayerG g{get(lname(l, "norm1")), get(lname(l, "wqkv")), get(lname(l, "wo")), get(lname(l, "norm2")), mo ? nullptr : get(lname(l, "w1")), mo ? nullptr : get(lname(l, "w2")), c.llama() && !mo ? get(lname(l, "w3")) : nullptr};
  if (mo) { g.router = get(lname(l, "router")); if (!front) { g.ew1.assign(c.experts, nullptr); g.ew2.assign(c.experts, nullptr); g.ew3.assign(c.experts, nullptr); for (int e = 0; e < c.experts; e++) { g.ew1[e] = get(ename(c, l, e, "w1")); g.ew2[e] = get(ename(c, l, e, "w2")); if (c.llama()) g.ew3[e] = get(ename(c, l, e, "w3")); } } }
  return g;
}
template <class F> inline LayerG layer_gg(const Config& c, int l, int gi, F get) {   // the gradient buffers of group shard "l<l>g<gi>"
  LayerG g{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr}; g.ew1.assign(c.experts, nullptr); g.ew2.assign(c.experts, nullptr); g.ew3.assign(c.experts, nullptr);
  for (int e = gi * c.egroup; e < std::min(c.experts, (gi + 1) * c.egroup); e++) { g.ew1[e] = get(ename(c, l, e, "w1")); g.ew2[e] = get(ename(c, l, e, "w2")); if (c.llama()) g.ew3[e] = get(ename(c, l, e, "w3")); }
  return g;
}

// Backward through one transformer block for ONE sequence. `a` = the activations saved by layer_forward; dx [T,d] holds the
// gradient wrt the block's OUTPUT on entry and wrt its INPUT on return. Parameter gradients are ACCUMULATED into g.
// Used by single-process training and by workers - one copy of the code, so both produce the same bits.
[[gnu::noinline]] inline void layer_backward(const Config& c, const LayerW& w, const LayerG& g, const LayerAct& a, float* dx, int T, float scale = 0.f, MoeBack* ext = nullptr) {   // ext (experts in group shards): the groups have already run backwards; ext holds their dxn2 and dgate, this block only finishes with the router   // scale > 0: also the gradient of the experts' load-balancing term (mixture of experts), at the loss gradient's scale
  const int d = c.d, H = c.heads, hd = d / H, ff = c.ff, KH = c.kv_heads(), qs = c.qkv_w();
  const float sc = 1.f / std::sqrt((float)hd);
  // Scratch is kept per thread between calls: fresh multi-MB allocations page-fault on first touch, and those faults serialise the pool.
  thread_local std::vector<float> da, dxn2, dO, dqkv, dxn1, dx1, dS, dh3;
  prof::Lap lap;
  da.resize((size_t)T * ff); dxn2.resize((size_t)T * d); dO.resize((size_t)T * d); dqkv.resize((size_t)T * qs); dxn1.resize((size_t)T * d);
  dS.resize((size_t)H * T * T); dx1.assign(dx, dx + (size_t)T * d);
  lap("b.alloc");
  if (c.moe()) { if (ext) { moe_router_backward(c, w, g, a.moe, a.xn2.data(), *ext, T, scale); memcpy(dxn2.data(), ext->dxn2.data(), (size_t)T * d * sizeof(float)); } else moe_mlp_backward(c, w, g, a.moe, a.xn2.data(), dx, T, dxn2.data(), scale); lap("b.moe"); }
  else {
  mm_tn(a.a.data(), dx, g.w2, ff, d, T, true); lap("b.dW2");
  mm_nt(dx, w.w2, da.data(), T, ff, d); lap("b.dA");
  if (c.llama()) {   // a = silu(h1) * h3:  dh3 = da * silu(h1),  dh1 = da * h3 * silu'(h1)
    dh3.resize((size_t)T * ff); const float *h1 = a.h1.data(), *h3 = a.h3.data(); float* dA = da.data(); float* d3 = dh3.data();
    for_blocks(da.size(), 16384, da.size() >= 65536, [&](size_t lo, size_t hi) { for (size_t i = lo; i < hi; i++) { const float da_i = dA[i]; d3[i] = da_i * silu1(h1[i]); dA[i] = da_i * h3[i] * silu_grad1(h1[i]); } }); lap("b.swiglu");
    mm_tn(a.xn2.data(), da.data(), g.w1, d, ff, T, true); mm_tn(a.xn2.data(), dh3.data(), g.w3, d, ff, T, true); lap("b.dW1,dW3");
    mm_nt(da.data(), w.w1, dxn2.data(), T, d, ff); mm_nt(dh3.data(), w.w3, dxn2.data(), T, d, ff, true); lap("b.dXn2");
  } else {
  act::gelu_backward(a.h1.data(), da.data(), da.size()); lap("b.gelu");
  mm_tn(a.xn2.data(), da.data(), g.w1, d, ff, T, true); lap("b.dW1");
  mm_nt(da.data(), w.w1, dxn2.data(), T, d, ff); lap("b.dXn2");
  }
  }
  rms_bwd(a.x1.data(), w.norm2, a.r2.data(), dxn2.data(), dx1.data(), g.norm2, T, d); lap("b.rms");
  mm_tn(a.o.data(), dx1.data(), g.wo, d, d, T, true); lap("b.dWo");
  mm_nt(dx1.data(), w.wo, dO.data(), T, d, d); lap("b.dO");
  att::backward(att::Args{a.qkv.data(), a.pr.data(), dO.data(), dS.data(), dqkv.data(), T, H, d, hd, sc, KH}); lap("b.attention");
  if (c.llama()) { const RopeTable& rt = rope_table(hd, c.ctx); float* dq = dqkv.data(); for_blocks((size_t)T, 16, (double)T * d >= 32768, [&](size_t lo, size_t hi) { for (size_t t = lo; t < hi; t++) rope_row(dq + t * qs, H, KH, hd, d, rt, (int)t, true); }); lap("b.rope"); }
  mm_tn(a.xn1.data(), dqkv.data(), g.wqkv, d, qs, T, true); lap("b.dWqkv");
  mm_nt(dqkv.data(), w.wqkv, dxn1.data(), T, d, qs); lap("b.dXn1");
  rms_bwd(a.xin.data(), w.norm1, a.r1.data(), dxn1.data(), dx1.data(), g.norm1, T, d); lap("b.rms");
  memcpy(dx, dx1.data(), (size_t)T * d * sizeof(float)); lap("b.copy");
  if ((size_t)T * ff * sizeof(float) > (64u << 20)) for (auto* v : {&da, &dxn2, &dO, &dqkv, &dxn1, &dx1, &dS, &dh3}) std::vector<float>().swap(*v);   // giant layers: do not hold on to it
}

// Cross-entropy of T positions against targets tg[0..T). Returns the SUM of per-position losses (double); if dlog != null also
// writes dlog = (softmax - onehot) * scale / T.
[[gnu::noinline]] inline double ce_loss_grad(const float* logits, const int* tg, int T, int V, float scale, float* dlog) {
  double loss = 0; std::vector<float> spare; if (!dlog) spare.resize(V);
  for (int t = 0; t < T; t++) {
    const float* lg = &logits[(size_t)t * V]; float* e = dlog ? &dlog[(size_t)t * V] : spare.data();   // (the exponentials go where the gradient will be)
    const float mx = *std::max_element(lg, lg + V);
    for (int v = 0; v < V; v++) e[v] = fm::exp(lg[v] - mx);
    float sum = 0; for (int v = 0; v < V; v++) sum += e[v];                                          // ONE order: ascending
    loss += -(lg[tg[t]] - mx - fm::log(sum));
    if (dlog) { for (int v = 0; v < V; v++) e[v] = e[v] / sum * scale / T; e[tg[t]] -= scale / T; }
  }
  return loss;
}

// Final norm + output projection + cross-entropy for ONE sequence: forward AND backward in one go (nothing has to be kept).
// x [T,d] = input of final_norm; tg = the T next-token targets; the gradient is scaled by `scale` (1/batch) on top of the 1/T mean.
// Accumulates grads of final_norm / lm_head into g_final / g_head, writes the gradient wrt x to dx_out [T,d]. Returns the mean loss.
[[gnu::noinline]] inline float head_loss_backward(const Config& c, const float* final_norm, const float* lm_head, float* g_final, float* g_head,
                                const float* x, const int* tg, int T, float scale, float* dx_out) {
  const int d = c.d, V = c.vocab;
  prof::Lap lap; std::vector<float> xf((size_t)T * d), rf(T), logits((size_t)T * V), dlog((size_t)T * V), dxf((size_t)T * d);
  rms_fwd(x, final_norm, xf.data(), rf.data(), T, d);
  sgemm(xf.data(), lm_head, logits.data(), T, V, d); lap("h.logits");
  double loss = ce_loss_grad(logits.data(), tg, T, V, scale, dlog.data()); lap("h.cross-entropy");
  mm_tn(xf.data(), dlog.data(), g_head, d, V, T, true);
  mm_nt(dlog.data(), lm_head, dxf.data(), T, d, V); lap("h.gemms");
  std::fill(dx_out, dx_out + (size_t)T * d, 0.f);
  rms_bwd(x, final_norm, rf.data(), dxf.data(), dx_out, g_final, T, d); lap("h.rms");
  return (float)(loss / T);
}
[[gnu::noinline]] inline void embed_backward(const Config& c, float* g_tok, float* g_pos, const int* tok, const float* dx, int T) {
  for (int t = 0; t < T; t++) for (int j = 0; j < c.d; j++) { g_tok[(size_t)tok[t] * c.d + j] += dx[(size_t)t * c.d + j]; if (g_pos) g_pos[(size_t)t * c.d + j] += dx[(size_t)t * c.d + j]; }
}

// ---- AdamW, shared by single-process training and by workers (one copy of the arithmetic => identical bits) ----
// `t` = 1-based step number (bias correction); clip_scale = min(1, clip / global_grad_norm).
struct AdamHyper { float lr, wd, b1, b2, clip_scale; int t; };
inline bool adamw_decays(const std::string& tensor) { return tensor.find("norm") == std::string::npos; }   // no weight decay on norm gains
[[gnu::noinline]] inline void adamw_tensor(float* w, const float* g, float* m, float* v, size_t n, const AdamHyper& h, bool decay) {
  const float bc1 = (float)(1.0 - fm::pow_int(h.b1, h.t)), bc2 = (float)(1.0 - fm::pow_int(h.b2, h.t));   // (not libm's pow)
  act::for_chunks(n, [&](size_t lo, size_t hi) {   // elementwise: chunks of 16384 (a multiple of the vector width), any thread count, same bits
    for (size_t i = lo; i < hi; i++) {
      float gi = g[i] * h.clip_scale;
      m[i] = h.b1 * m[i] + (1 - h.b1) * gi; v[i] = h.b2 * v[i] + (1 - h.b2) * gi * gi;
      float upd = (m[i] / bc1) / (std::sqrt(v[i] / bc2) + 1e-8f);
      w[i] -= h.lr * (upd + (decay ? h.wd * w[i] : 0.f));
    }
  });
}
inline uint64_t fnv_bytes(const void* p, size_t n) { uint64_t h = 1469598103934665603ull; const unsigned char* b = (const unsigned char*)p; for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; } return h; }
// Sum of squares of one gradient tensor (double). The global norm is the sum of these over tensors IN NAME ORDER.
[[gnu::noinline]] inline double grad_sumsq(const float* g, size_t n) { double ts = 0; for (size_t i = 0; i < n; i++) ts += (double)g[i] * g[i]; return ts; }
[[gnu::noinline]] inline float grad_clip_scale(double total_sumsq, float clip, float& norm) { norm = (float)std::sqrt(total_sumsq); return norm > clip ? clip / norm : 1.f; }

// Deterministic per-tensor init (seeded by name), usable without a Model instance.
inline void init_tensor(const Config& c, const std::string& name, float* w, size_t n, uint64_t seed, float stddev = 0.02f) {
  if (name.find("norm") != std::string::npos) { std::fill(w, w + n, 1.f); return; }
  std::mt19937_64 g(seed ^ fm::hash_name(name));   // (not std::hash / std::normal_distribution: their algorithms are the library's own)
  fm::Gauss nd(g);
  float sd = stddev;
  if (name.size() > 3 && (name.ends_with(".wo") || name.ends_with(".w2"))) sd = stddev / std::sqrt(2.f * c.layers);
  for (size_t i = 0; i < n; i++) w[i] = nd() * sd;
}

class Model {
 public:
  using Resolver = std::function<float*(const std::string&)>;
  struct P { size_t n; float* w; std::vector<float> g, m, v; };
  Config c;
  std::map<std::string, P> p;
  int adam_t = 0;

  Model(const Config& cfg, const Resolver& resolve) : c(cfg) {
    for (auto& s : model_specs(c)) { size_t n = spec_numel(s); p[s.name] = P{n, resolve(s.name), {}, {}, {}}; }
  }
  float* W(const std::string& n) { return p.at(n).w; }
  // Serving in int8 (src/quant.hpp): the five matrices of every block and the head are quantized into private copies, and forward / forward_kv use them. Training must not run in this mode.
  struct QT { std::vector<int8_t> q; std::vector<float> s; };
  std::map<std::string, QT> qt_; bool int8_ = false;
  void enable_int8(float levels = q8::levels()) {
    auto one = [&](const std::string& n, int K, int N) { QT& t = qt_[n]; t.q.resize(q8::qbytes(K, N)); t.s.resize(q8::sfloats(N)); q8::quantize(W(n), K, N, t.q.data(), t.s.data(), levels); };
    for (int l = 0; l < c.layers; l++) { one(lname(l, "wqkv"), c.d, c.qkv_w()); one(lname(l, "wo"), c.d, c.d); if (!c.moe()) { one(lname(l, "w1"), c.d, c.ff); one(lname(l, "w2"), c.ff, c.d); if (c.llama()) one(lname(l, "w3"), c.d, c.ff); }
      else for (int e = 0; e < c.experts; e++) { one(ename(c, l, e, "w1"), c.d, c.ff); one(ename(c, l, e, "w2"), c.ff, c.d); if (c.llama()) one(ename(c, l, e, "w3"), c.d, c.ff); } }
    one("lm_head", c.d, c.vocab); int8_ = true;
  }
  QW qw(const std::string& n) { auto it = qt_.find(n); return int8_ && it != qt_.end() ? QW{it->second.q.data(), it->second.s.data()} : QW{}; }
  LayerW lw(int l) { return int8_ ? layer_wq(c, l, [&](const std::string& n) { return W(n); }, [&](const std::string& n) { return qw(n); }) : layer_w(c, l, [&](const std::string& n) { return W(n); }); }
  float* G(const std::string& n) { return p.at(n).g.data(); }

  void init_random(uint64_t seed, float stddev = 0.02f) {
    for (auto& [name, q] : p) init_tensor(c, name, q.w, q.n, seed, stddev);
  }
  void zero_grads() { for (auto& [n, q] : p) q.g.assign(q.n, 0.f); }

  struct Acts { int T = 0; std::vector<LayerAct> L; std::vector<float> xl, xf, rf, logits; };
  Acts ws_;   // reused by fwd_bwd: allocating ~10 MB of activations per layer and sequence page-faults every time

  void forward(const int* tok, int T, Acts& A) {
    const int d = c.d, V = c.vocab;
    A.T = T; A.L.resize(c.layers);
    std::vector<float> x((size_t)T * d);
    embed_forward(c, W("tok_emb"), c.llama() ? nullptr : W("pos_emb"), tok, T, x.data());
    for (int l = 0; l < c.layers; l++) {
      LayerW w = lw(l);
      layer_forward(c, w, x.data(), T, A.L[l]);
    }
    A.xl = x; A.xf.resize((size_t)T * d); A.rf.resize(T); A.logits.resize((size_t)T * V);
    rms_fwd(x.data(), W("final_norm"), A.xf.data(), A.rf.data(), T, d);
    gemm_w(A.xf.data(), W("lm_head"), qw("lm_head"), A.logits.data(), T, V, d);
  }

  // seq has T+1 tokens: inputs seq[0..T), targets seq[1..T]. If scale>0, accumulates grads
  // (scaled by `scale`, on top of the 1/T mean). Returns mean cross-entropy.
  float fwd_bwd(const int* seq, int T, float scale) {
    const int d = c.d;
    prof::Lap lap; Acts& A = ws_; forward(seq, T, A); lap("forward total");
    if (scale <= 0) return (float)(ce_loss_grad(A.logits.data(), seq + 1, T, c.vocab, 0.f, nullptr) / T);
    std::vector<float> dx((size_t)T * d);
    float loss = head_loss_backward(c, W("final_norm"), W("lm_head"), G("final_norm"), G("lm_head"), A.xl.data(), seq + 1, T, scale, dx.data());
    for (int l = c.layers - 1; l >= 0; l--) {
      LayerW w = layer_w(c, l, [&](const std::string& n) { return W(n); });
      LayerG g = layer_g(c, l, [&](const std::string& n) { return G(n); });
      layer_backward(c, w, g, A.L[l], dx.data(), T, scale);
    }
    lap("backward total (incl. head)");
    embed_backward(c, G("tok_emb"), c.llama() ? nullptr : G("pos_emb"), seq, dx.data(), T); lap("embed bwd");
    return loss;
  }

  // Gradient accumulation for a batch in G data-parallel GROUPS - the canonical order of distributed data-parallel training: the sequences are cut into G
  // contiguous ranges, each range accumulates into its own zeroed gradient, and the group gradients are added in group order, left to right. G = 1 is plain
  // sequential accumulation. Returns the sum of the per-sequence mean losses. (The gradients end up in P::g.)
  double fwd_bwd_groups(const std::vector<std::vector<int>>& batch, int T, int groups) {
    const int B = (int)batch.size(); double loss = 0;
    if (groups <= 1) { for (int b = 0; b < B; b++) loss += fwd_bwd(batch[b].data(), T, 1.f / B); return loss; }
    std::map<std::string, std::vector<float>> total;
    for (int g = 0; g < groups; g++) {
      zero_grads();
      for (int b = B * g / groups; b < B * (g + 1) / groups; b++) loss += fwd_bwd(batch[b].data(), T, 1.f / B);
      if (g == 0) for (auto& [n, q] : p) total[n] = q.g;
      else for (auto& [n, q] : p) { auto& t = total[n]; for (size_t i = 0; i < q.n; i++) t[i] = t[i] + q.g[i]; }
    }
    for (auto& [n, q] : p) q.g = std::move(total[n]);
    return loss;
  }

  // AdamW with global-norm gradient clipping. Returns the pre-clip grad norm.
  float adam_step(float lr, float wd = 0.1f, float clip = 1.f, float b1 = 0.9f, float b2 = 0.95f) {
    prof::Lap lap; double sq = 0; for (auto& [n, q] : p) sq += grad_sumsq(q.g.data(), q.n);   // per tensor, then summed in name order (the distributed trainer does the same)
    lap("adam.gradnorm");
    float norm; float cs = grad_clip_scale(sq, clip, norm);
    adam_t++;
    AdamHyper h{lr, wd, b1, b2, cs, adam_t};
    for (auto& [name, q] : p) {
      if (q.m.empty()) { q.m.assign(q.n, 0.f); q.v.assign(q.n, 0.f); }
      adamw_tensor(q.w, q.g.data(), q.m.data(), q.v.data(), q.n, h, adamw_decays(name));
    }
    lap("adam.update");
    return norm;
  }

  // n new tokens at positions pos.. through the whole stack using/refilling `kv`; last-position logits.
  void forward_kv(const int* tok, int n, int pos, KVState& kv, std::vector<float>& logits) {
    const int d = c.d;
    if (kv.layers.size() != (size_t)c.layers) { if (pos != 0) throw std::runtime_error("KV cache missing"); kv.reset(c); }
    std::vector<float> x((size_t)n * d);
    embed_forward(c, W("tok_emb"), c.llama() ? nullptr : W("pos_emb"), tok, n, x.data(), pos);
    for (int l = 0; l < c.layers; l++) {
      LayerW w = lw(l);
      if (pos > kv.layers[l].len) throw std::runtime_error("KV cache behind position");
      layer_forward_kv(c, w, x.data(), n, pos, kv.layers[l]);
    }
    logits.resize(c.vocab);
    head_last(c, W("final_norm"), W("lm_head"), &x[(size_t)(n - 1) * d], logits.data(), qw("lm_head"));
  }

  // Autoregressive sampling with a KV cache. emit(byte) returns false to stop.
  void generate(std::vector<int> toks, int max_new, float temp, int top_k, std::mt19937_64& rng, const std::function<bool(int)>& emit) {
    if (toks.empty()) toks.push_back(10);
    KVState kv; WindowState ws; std::vector<float> lg;
    for (int n = 0; n < max_new; n++) {
      window_advance(ws, (int)toks.size(), c.ctx);
      forward_kv(&toks[ws.start + ws.have], (int)toks.size() - ws.start - ws.have, ws.have, kv, lg);
      ws.have = (int)toks.size() - ws.start;
      int next = sample_logits(lg, temp, top_k, rng); toks.push_back(next);
      if (!emit(next)) break;
    }
  }
};

}  // namespace swarm
