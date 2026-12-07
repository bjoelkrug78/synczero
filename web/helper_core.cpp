// The browser's training core: an ISLAND (src/islands.hpp, IslandCore) as a WebAssembly module. JavaScript puts bytes into a buffer, calls these functions and reads the results back.
//   hc_buffer(n)                              a buffer of n bytes to write the next input into (returns its address)
//   hc_init(shape_len, tok_len, text_len, id_len)  the buffer holds [shape line][tokenizer text][training text][island id]: the model's shape ("vocab d layers heads ctx ff"), ...
//   hc_set_weights(len)                       the buffer holds the model's weights as the coordinator sends them (float32, every tensor in model_specs order)
//   hc_train(steps, batch, lr)                local training from those weights; returns the last loss (NaN: see hc_error)
//   hc_delta(q8)                              the change of the weights (base - theta) as the coordinator wants it; returns its length, hc_out() its address
// Built twice from this file: as a WASI reactor for the browser (scripts/build-helper-wasm.sh) and, with HC_SELFTEST, as a program that runs a fixed round and prints a fingerprint: native and WebAssembly must print the same.
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include "../src/island_core.hpp"
using namespace swarm;
#ifdef __wasi__
#define HC_EXPORT(n) extern "C" __attribute__((export_name(#n)))
#else
#define HC_EXPORT(n) extern "C"
#endif
static std::unique_ptr<islands::IslandCore> g_core; static std::string g_in, g_out, g_err;
HC_EXPORT(hc_buffer) char* hc_buffer(int n) { g_in.assign((size_t)n, '\0'); return &g_in[0]; }
HC_EXPORT(hc_error) const char* hc_error() { return g_err.c_str(); }
HC_EXPORT(hc_out) const char* hc_out() { return g_out.data(); }
HC_EXPORT(hc_init) int hc_init(int shape_len, int tok_len, int text_len, int id_len) {
  try {
    if ((size_t)shape_len + tok_len + text_len + id_len != g_in.size()) { g_err = "hc_init: the buffer does not hold what the lengths say"; return -1; }
    const std::string shape = g_in.substr(0, shape_len), tok = g_in.substr(shape_len, tok_len), text = g_in.substr((size_t)shape_len + tok_len, text_len), id = g_in.substr((size_t)shape_len + tok_len + text_len, id_len);
    g_core = std::make_unique<islands::IslandCore>(); if (!g_core->init(shape, tok, text, id, g_err)) { g_core.reset(); return -1; } return 0;
  } catch (std::exception& e) { g_err = std::string("hc_init: ") + e.what(); g_core.reset(); return -1; }
}
HC_EXPORT(hc_set_weights) int hc_set_weights(int len) {
  try { if (!g_core) { g_err = "not initialised"; return -1; } if ((size_t)len != g_in.size()) { g_err = "hc_set_weights: wrong length"; return -1; } if (!g_core->set_weights(g_in)) { g_err = "the weights have the wrong size for this model"; return -1; } return 0; }
  catch (std::exception& e) { g_err = std::string("hc_set_weights: ") + e.what(); return -1; }
}
HC_EXPORT(hc_set_work) int hc_set_work(int part_len, int unit) {   // the buffer holds the part's name ("all", "base", "e3"): which part of the model this island trains, and the work unit number
  try { if (!g_core) { g_err = "not initialised"; return -1; } if ((size_t)part_len != g_in.size()) { g_err = "hc_set_work: wrong length"; return -1; } g_core->set_work(g_in, unit); return 0; } catch (std::exception& e) { g_err = std::string("hc_set_work: ") + e.what(); return -1; }
}
HC_EXPORT(hc_set_text) int hc_set_text(int len) {   // the buffer holds other training text (a part's chunks): used from the next round on
  try { if (!g_core) { g_err = "not initialised"; return -1; } if ((size_t)len != g_in.size()) { g_err = "hc_set_text: wrong length"; return -1; } if (!g_core->set_text(g_in)) { g_err = "too little text"; return -1; } return 0; } catch (std::exception& e) { g_err = std::string("hc_set_text: ") + e.what(); return -1; }
}
HC_EXPORT(hc_train) float hc_train(int steps, int batch, float lr) {
  try { if (!g_core) { g_err = "not initialised"; return NAN; } return g_core->train(steps, batch, lr); } catch (std::exception& e) { g_err = std::string("hc_train: ") + e.what(); return NAN; }
}
HC_EXPORT(hc_delta) int hc_delta(int q8) {
  try { if (!g_core) { g_err = "not initialised"; return -1; } g_out = g_core->delta(q8 != 0); return (int)g_out.size(); } catch (std::exception& e) { g_err = std::string("hc_delta: ") + e.what(); return -1; }
}
#ifdef HC_SELFTEST
// A fixed round: a tiny model with weights from init_tensor, 6 KB of text from a plain generator, 6 steps, then the f32 and the q8 delta - printed as hashes. Same bits natively and in WebAssembly.
static uint64_t fnv(const std::string& s) { uint64_t h = 1469598103934665603ull; for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; } return h; }
int main() {
  Config c; c.vocab = 256; c.d = 32; c.layers = 2; c.heads = 2; c.ctx = 24; c.ff = 64; std::string weights;
  { std::map<std::string, std::vector<float>> st; for (auto& sp : model_specs(c)) { st[sp.name].assign(spec_numel(sp), 0.f); init_tensor(c, sp.name, st[sp.name].data(), st[sp.name].size(), 3, 0.08f); }
    weights = islands::pack_weights(c, [&](const std::string& n) { return (const float*)st.at(n).data(); }); }
  std::string text; uint32_t x = 12345; for (int i = 0; i < 6000; i++) { x = x * 1664525u + 1013904223u; text += (char)('a' + (x >> 24) % 26); if (i % 7 == 6) text += ' '; }
  const std::string shape = "256 32 2 2 24 64"; char* b = hc_buffer((int)(shape.size() + text.size() + 8)); memcpy(b, shape.data(), shape.size()); memcpy(b + shape.size(), text.data(), text.size()); memcpy(b + shape.size() + text.size(), "island-a", 8);
  if (hc_init((int)shape.size(), 0, (int)text.size(), 8) != 0) { printf("init failed: %s\n", hc_error()); return 1; }
  b = hc_buffer((int)weights.size()); memcpy(b, weights.data(), weights.size()); if (hc_set_weights((int)weights.size()) != 0) { printf("weights failed: %s\n", hc_error()); return 1; }
  const float loss = hc_train(6, 4, 3e-3f); if (std::isnan(loss)) { printf("train failed: %s\n", hc_error()); return 1; }
  uint32_t lb; memcpy(&lb, &loss, 4); const int n32 = hc_delta(0); const uint64_t h32 = fnv(std::string(hc_out(), (size_t)n32)); const int n8 = hc_delta(1); const uint64_t h8 = fnv(std::string(hc_out(), (size_t)n8));
  printf("loss %08x f32 %d bytes %016llx q8 %d bytes %016llx\n", lb, n32, (unsigned long long)h32, n8, (unsigned long long)h8); return 0;
}
#endif
