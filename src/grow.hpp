// Function-preserving growth (docs/DESIGN.md, "Growing the model as resources arrive"): the grown model computes EXACTLY what the old one did.
//  * deeper: new residual blocks whose two output projections (wo, w2) are zero, so a block returns x + 0; its norm gains are 1, wqkv and w1 random.
//  * wider MLP: new neurons = extra COLUMNS of w1 [d, ff] (random) and extra ROWS of w2 [ff, d] (zero), appended at the end of the fma chain over ff,
//    so the sum over the old neurons is untouched and the new terms are exact zeros.
// Both are bit-exact under the numerics contract (every output element is one fixed-order fma chain). The same function grows Adam's moments
// (old values copied into the new layout, new entries zero), so a checkpoint can be grown too. The attention width is tied to d in this model
// (heads x head size = d), so more heads would mean a wider residual stream, which is not exact: not offered here.
#pragma once
#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include "model.hpp"
#include "shards.hpp"
#include "moe.hpp"
#include "widen.hpp"

namespace swarm {

struct GrowSpec { int add_layers = 0; int at = -1; int new_ff = 0; int widen = 0; /* factor 2..8: d, heads and kv heads times it (src/widen.hpp); alone */ int expert_group = 0; /* G >= 1: the experts of every block move into group shards of G experts (a swarm with experts inside its blocks; nothing else changes) */ int split = -1; /* J >= 0: expert J of every block is copied into a NEW expert (a model that has experts inside its blocks; alone) */ int experts = 0, topk = 2; /* >= 2: every block's MLP becomes that many experts (src/moe.hpp, upcycled); alone */ };   // at: index of the first NEW layer in the grown model (-1: on top, just below the head)
using TensorMap = std::map<std::string, std::vector<float>>;           // tensors by name

inline Config grown_config(const Config& c, const GrowSpec& g) { if (g.split >= 0) { Config n = c; n.experts = c.experts + 1; n.split = g.split; return n; } if (g.expert_group > 0) { Config n = c; n.egroup = g.expert_group; return n; } if (g.widen > 1) return widened_config(c, g.widen); if (g.experts > 1) { Config n = c; n.experts = g.experts; n.topk = g.topk; return n; } Config n = c; n.layers += g.add_layers; if (g.new_ff > 0) n.ff = g.new_ff; return n; }

// A block tensor's name: "l3.wo", "l3.e5.w1" or, with the experts in group shards, "l3g1.e5.w1" - the layer, the group suffix ("" or "g1"), the rest ("e5.w1") and the base part ("w1": the expert's number dropped).
struct BlockName { int layer = -1; std::string suffix, rest, part; };
inline BlockName split_block_name(const std::string& name) {
  BlockName b; const size_t dot = name.find('.'); if (dot == std::string::npos || name.size() < 2 || name[0] != 'l' || !isdigit((unsigned char)name[1])) return b;
  size_t i = 1; while (i < dot && isdigit((unsigned char)name[i])) i++; b.layer = atoi(name.c_str() + 1); b.suffix = name.substr(i, dot - i); b.rest = name.substr(dot + 1); b.part = b.rest;
  if (b.part.size() > 3 && b.part[0] == 'e' && isdigit((unsigned char)b.part[1])) b.part = b.part.substr(b.part.find('.') + 1);
  return b;
}
inline std::string block_name(int layer, const std::string& suffix, const std::string& rest) { return "l" + std::to_string(layer) + suffix + "." + rest; }
// Experts moving into group shards: a tensor of the new model, under its name in the old one ("l3g1.e5.w1" was "l3.e5.w1"; everything else keeps its name).
inline std::string pre_group_name(const std::string& name) { const BlockName b = split_block_name(name); return b.layer < 0 || b.suffix.empty() ? name : block_name(b.layer, "", b.rest); }
inline TensorMap convert_shard_tensors(const Config& nc, const std::string& target, const TensorMap& old) { TensorMap out; for (auto& sp : shard_specs(nc, target)) out[sp.name] = old.at(pre_group_name(sp.name)); return out; }
// One tensor of a block that already existed, in the model grown to nc.ff (`name` = its name there, `ov` = the old tensor).
inline std::vector<float> grow_block_tensor(const Config& oc, const Config& nc, const std::string& name, const std::string& part, const std::vector<float>& ov, bool weights, uint64_t seed) {
  const std::string bp = split_block_name(name).part.empty() ? part : split_block_name(name).part;   // (an expert's matrix is grown like the dense one)
  if (nc.ff == oc.ff || (bp != "w1" && bp != "w2" && bp != "w3")) return ov;
  std::vector<float> v((size_t)nc.d * nc.ff, 0.f);
  if (bp == "w1" || bp == "w3") {   // [d, ff]: extra columns, random for weights, zero for moments
    if (weights) init_tensor(nc, name, v.data(), v.size(), seed);
    for (int r = 0; r < oc.d; r++) std::copy(ov.begin() + (size_t)r * oc.ff, ov.begin() + (size_t)(r + 1) * oc.ff, v.begin() + (size_t)r * nc.ff);
  } else std::copy(ov.begin(), ov.end(), v.begin());   // w2 [ff, d]: extra rows at the end stay zero
  return v;
}
// One tensor of a NEW block: wo and w2 zero (so the block adds nothing to the residual stream), norm gains 1, wqkv and w1 random; moments zero.
inline std::vector<float> new_block_tensor(const Config& nc, const std::string& name, const std::string& part, size_t n, bool weights, uint64_t seed) {
  const std::string bp = split_block_name(name).part.empty() ? part : split_block_name(name).part;
  std::vector<float> v(n, 0.f); if (weights && bp != "wo" && bp != "w2") init_tensor(nc, name, v.data(), n, seed); return v;
}
// The tensors of ONE block shard ("l3") grown to nc.ff, from the shard's old tensors by name.
inline TensorMap grow_shard_tensors(const Config& oc, const Config& nc, const std::string& shard, const TensorMap& old, bool weights, uint64_t seed) {
  TensorMap out;
  if (nc.egroup > 0 && oc.egroup == 0 && oc.moe()) return convert_shard_tensors(nc, shard, old);   // the experts move into group shards: the same numbers under new names
  if (nc.moe() && !oc.moe()) {   // dense -> experts: the block's MLP is copied into every expert (exact), the router starts small and random (src/moe.hpp)
    TensorMap out; const int l = shard.size() > 1 && shard[0] == 'l' ? atoi(shard.c_str() + 1) : -1; TensorMap up; if (l >= 0) up = moe::upcycle_block(oc, l, nc.experts, old, weights, weights ? kWidenNoise : 0.f, 0.02f, seed);
    for (auto& sp : shard_specs(nc, shard)) { auto it = up.find(sp.name); out[sp.name] = it != up.end() ? it->second : old.at(sp.name); } return out;
  }
  if (oc.moe() && nc.moe() && nc.experts == oc.experts + 1 && nc.split >= 0 && nc.egroup == 0 && nc.d == oc.d) {   // an expert is split: the new expert (the last) is a copy of expert J, its router column a copy of J's, each slightly off so that the two can drift apart
    const int J = nc.split, E = oc.experts; const bool isblock = shard.size() > 1 && shard[0] == 'l' && isdigit((unsigned char)shard[1]);
    auto jitter = [&](std::vector<float>& v, uint64_t sd) { if (!weights) return; uint64_t x = sd * 6364136223846793005ull + 1442695040888963407ull; for (auto& f : v) { x = x * 6364136223846793005ull + 1442695040888963407ull; const float u = (float)((x >> 40) & 0xFFFF) / 32768.f - 1.f; f *= 1.f + kWidenNoise * u; } };
    for (auto& sp : shard_specs(nc, shard)) {
      auto it = old.find(sp.name); if (it != old.end() && it->second.size() == spec_numel(sp)) { out[sp.name] = it->second; continue; }
      const std::string eN = ".e" + std::to_string(E) + "."; const size_t q = sp.name.find(eN);
      if (isblock && q != std::string::npos) { std::string src = sp.name; src.replace(q, eN.size(), ".e" + std::to_string(J) + "."); std::vector<float> v = old.at(src); if (weights) jitter(v, seed + (uint64_t)sp.name.size() * 131 + (uint64_t)sp.name[1]); else std::fill(v.begin(), v.end(), 0.f); out[sp.name] = v; continue; }
      if (isblock && sp.name.size() > 7 && sp.name.compare(sp.name.size() - 7, 7, ".router") == 0) {   // [d][E] -> [d][E+1]: a new column
        const std::vector<float>& ov = old.at(sp.name); const size_t d = ov.size() / (size_t)E; std::vector<float> v(d * (size_t)(E + 1), 0.f);
        for (size_t i = 0; i < d; i++) { for (int e = 0; e < E; e++) v[i * (E + 1) + e] = ov[i * E + e]; v[i * (E + 1) + E] = weights ? ov[i * E + J] * (1.f - 4 * kWidenNoise) : 0.f; }
        out[sp.name] = v; continue; }
      throw std::runtime_error("splitting expert " + std::to_string(J) + ": do not know where tensor " + sp.name + " comes from");
    }
    return out;
  }
  if (nc.d != oc.d) { for (auto& sp : shard_specs(nc, shard)) out[sp.name] = widen_tensor(oc, nc.d / oc.d, sp.name, old.at(sp.name), weights, kWidenNoise, seed); return out; }   // wider residual stream: every shard
  for (auto& sp : shard_specs(nc, shard)) out[sp.name] = grow_block_tensor(oc, nc, sp.name, sp.name.substr(sp.name.find('.') + 1), old.at(sp.name), weights, seed);
  return out;
}

// The tensors of the grown model. weights = true: new parameters get their initial values; false (Adam moments): new entries are zero.
inline TensorMap grow_tensors(const Config& oc, const GrowSpec& g, const TensorMap& old, bool weights, uint64_t seed) {
  if (g.split >= 0) {
    if (g.add_layers || g.new_ff || g.widen || g.experts || g.expert_group || !oc.moe() || oc.egroup > 0 || g.split >= oc.experts) throw std::runtime_error("--split-expert J (0..experts-1) copies expert J of every block into a new expert, in a model that has its experts inside its blocks; it is done on its own");
    const Config nc = grown_config(oc, g); TensorMap out;
    for (auto& s : model_specs(nc)) { const std::string sh = shard_of(s.name); if (!out[s.name].empty()) continue; for (auto& [n, v] : grow_shard_tensors(oc, nc, sh, old, weights, seed)) out[n] = v; }
    return out;
  }
  if (g.expert_group > 0) {
    if (g.add_layers || g.new_ff || g.widen || g.experts || !oc.moe() || oc.egroup > 0 || g.expert_group >= oc.experts) throw std::runtime_error("--expert-group G (1..experts-1) moves the experts of a swarm that has them inside its blocks into group shards; it is done on its own");
    TensorMap out; const Config nc = grown_config(oc, g); for (auto& s : model_specs(nc)) out[s.name] = old.at(pre_group_name(s.name)); return out;
  }
  if (g.experts > 1) {
    if (g.add_layers || g.new_ff || g.widen || oc.moe()) throw std::runtime_error("growing into experts is done on its own, on a dense model");
    const Config nc = grown_config(oc, g); TensorMap out;
    for (auto& s : model_specs(nc)) { out[s.name].clear(); }
    for (auto& s : model_specs(nc)) { const std::string sh = shard_of(s.name); if (!out[s.name].empty()) continue; for (auto& [n, v] : grow_shard_tensors(oc, nc, sh, old, weights, seed)) out[n] = v; }
    return out;
  }
  if (g.widen > 1) { if (g.add_layers || g.new_ff) throw std::runtime_error("widening the model is done on its own (not together with --add-layers or --ff)"); return widen_tensors(oc, g.widen, old, weights, weights ? kWidenNoise : 0.f, seed); }
  if (g.add_layers < 0 || (g.new_ff > 0 && g.new_ff < oc.ff)) throw std::runtime_error("a model can only grow");
  const int at = g.at < 0 ? oc.layers : g.at, add = g.add_layers;
  if (at > oc.layers) throw std::runtime_error("--at " + std::to_string(at) + " is beyond the last layer (" + std::to_string(oc.layers) + ")");
  const Config nc = grown_config(oc, g);
  TensorMap out;
  for (auto& s : model_specs(nc)) {
    const size_t n = spec_numel(s); const std::string& name = s.name;
    if (name[0] == 'l' && isdigit((unsigned char)name[1])) {
      const BlockName bn = split_block_name(name); const int li = bn.layer; const std::string part = name.substr(name.find('.') + 1);
      if (li >= at && li < at + add) out[name] = new_block_tensor(nc, name, part, n, weights, seed);
      else {
        const int oi = li < at ? li : li - add; const std::vector<float>& ov = old.at(block_name(oi, bn.suffix, bn.rest));
        out[name] = grow_block_tensor(oc, nc, name, part, ov, weights, seed);
        if (out[name].size() != n) throw std::runtime_error("tensor " + name + " has an unexpected size");
      }
    } else out[name] = old.at(name);
  }
  return out;
}

}  // namespace swarm
