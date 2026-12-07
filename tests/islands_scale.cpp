// How many islands help? A small model, text cut into disjoint slices (one per island), ROUNDS of: every island starts from the shared weights, trains H local steps (float32, Adam kept between rounds), the K updates are
// averaged (float32) and applied by the outer step (Nesterov momentum, the code the swarm uses). K islands working at the same time take the time of ONE island, so "loss after r rounds" is the loss after the same wall-clock time.
// For each K it also trains ONE island with a K times larger batch (the ideal: the same tokens per round, no averaging of separately trained copies).
//   islands_scale [--ks 1,4,16,64] [--rounds 20] [--local-steps 20] [--batch 4] [--outer-lr 1.0] [--momentum 0.5] [--lr 3e-3] [--text FILE] [--threads 32]
#include <atomic>
#include <cstdio>
#include <fstream>
#include <thread>
#include "island_core.hpp"
using namespace swarm;
using swarm::islands::IslandCore; using swarm::islands::Tensors;
static std::string arg(int argc, char** argv, const char* k, const char* d) { for (int i = 1; i + 1 < argc; i++) if (std::string(argv[i]) == k) return argv[i + 1]; return d; }
static double heldout(const Config& c, Tensors& w, const std::string& text) {
  Model m(c, [&](const std::string& n) { return w.at(n).data(); }); double s = 0; std::vector<int> seq(c.ctx + 1); const int K = 32;
  for (int i = 0; i < K; i++) { const size_t st = (text.size() - c.ctx - 2) * i / (K - 1); for (int k = 0; k <= c.ctx; k++) seq[k] = (unsigned char)text[st + k]; s += m.fwd_bwd(seq.data(), c.ctx, 0.f); }
  return s / K;   // (fwd_bwd returns the summed loss of the sequence's positions: divide by length for nats per byte)
}
int main(int argc, char** argv) {
  std::string ks = arg(argc, argv, "--ks", "1,4,16,64"); const int R = atoi(arg(argc, argv, "--rounds", "20").c_str()), H = atoi(arg(argc, argv, "--local-steps", "20").c_str()), B = atoi(arg(argc, argv, "--batch", "4").c_str()), maxthr = atoi(arg(argc, argv, "--threads", "32").c_str());
  const float olr = (float)atof(arg(argc, argv, "--outer-lr", "1.0").c_str()), mom = (float)atof(arg(argc, argv, "--momentum", "0.5").c_str()), lr = (float)atof(arg(argc, argv, "--lr", "3e-3").c_str());
  std::string text; for (const char* f : {"src/model.hpp", "src/master.hpp", "src/net.hpp", "src/dtrain.hpp", "src/worker.hpp", "src/islands.hpp", "README.md", "docs/DESIGN.md"}) { std::ifstream in(f); text.append(std::istreambuf_iterator<char>(in), {}); }
  if (const std::string tf = arg(argc, argv, "--text", ""); !tf.empty()) { std::ifstream in(tf); text.assign(std::istreambuf_iterator<char>(in), {}); }
  const size_t hold = std::min<size_t>(text.size() / 10, 200000); const std::string held = text.substr(text.size() - hold), train = text.substr(0, text.size() - hold);
  Config c; c.d = 64; c.layers = 2; c.heads = 4; c.ctx = 32; c.ff = 256; const std::string shape = "256 64 2 4 32 256";
  std::vector<int> Ks; { std::string t; for (size_t i = 0; i <= ks.size(); i++) { if (i == ks.size() || ks[i] == ',') { if (!t.empty()) Ks.push_back(atoi(t.c_str())); t.clear(); } else t += ks[i]; } }
  printf("%zu bytes of training text, %zu held out; model d=64 x2 layers; %d rounds of %d local steps, batch %d per island, outer lr %.2f momentum %.2f\n", train.size(), held.size(), R, H, B, (double)olr, (double)mom);
  printf("%-26s %8s %8s %8s %8s %8s   (held-out loss in nats per byte; one round = the time of one island)\n", "", "r=1", "r=5", "r=10", "r=15", "r=" "R");
  auto run = [&](int K, int batch, const char* label) {
    Tensors W, V; for (auto& sp : model_specs(c)) { W[sp.name].assign(spec_numel(sp), 0.f); V[sp.name].assign(spec_numel(sp), 0.f); init_tensor(c, sp.name, W[sp.name].data(), W[sp.name].size(), 7, 0.08f); }
    std::vector<std::unique_ptr<IslandCore>> isl(K); const size_t sl = train.size() / K;
    for (int k = 0; k < K; k++) { isl[k] = std::make_unique<IslandCore>(); std::string err; if (!isl[k]->init(shape, "", train.substr(k * sl, sl), "island-" + std::to_string(k), err)) { printf("island %d: %s\n", k, err.c_str()); return; } }
    std::vector<double> at; std::string row;
    for (int r = 1; r <= R; r++) {
      const std::string base = islands::pack_weights(c, [&](const std::string& n) { return (const float*)W.at(n).data(); }); std::vector<std::string> deltas(K); std::atomic<int> next{0};
      std::vector<std::thread> th; for (int t = 0; t < std::min(K, maxthr); t++) th.emplace_back([&] { for (int k; (k = next++) < K;) { isl[k]->set_weights(base); isl[k]->train(H, batch, lr); deltas[k] = isl[k]->delta(false); } });
      for (auto& t : th) t.join();
      Tensors mean; for (auto& kv : W) mean[kv.first].assign(kv.second.size(), 0.f);
      for (int k = 0; k < K; k++) { Tensors d; islands::decode_delta(c, deltas[k], false, d); for (auto& kv : d) { auto& m = mean[kv.first]; for (size_t i = 0; i < m.size(); i++) m[i] += kv.second[i] / (float)K; } }
      for (auto& kv : W) islands::outer_apply(kv.second.data(), V[kv.first].data(), mean[kv.first].data(), kv.second.size(), 1.f, olr, mom);
      if (r == 1 || r == 5 || r == 10 || r == 15 || r == R) { char b[24]; snprintf(b, sizeof b, " %8.3f", heldout(c, W, held)); row += b; }
    }
    printf("%-26s%s\n", label, row.c_str()); fflush(stdout);
  };
  for (int K : Ks) { char l[64]; snprintf(l, sizeof l, "%d islands (batch %d)", K, B); run(K, B, l); if (K > 1) { snprintf(l, sizeof l, "1 island, batch %d (ideal)", B * K); run(1, B * K, l); } }
  return 0;
}
