// The swarm's standing-training INTENT (docs/DESIGN.md, "A living model that hibernates"): the options of the trainer that the swarm keeps running by itself.
// The owner states it once (`synczero ctl train on --batch 8 --lr 3e-3 ...`), it becomes part of the swarm's replicated state, and from then on a node that holds the
// owner's key runs the trainer whenever the swarm is awake - also after the whole swarm has been off. It is a list of trainer options, nothing else: it is checked here
// (by the leader that stores it and by the node that runs it) so that the state can never make a node run anything but a standing training run.
#pragma once
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace swarm::intent {

inline const std::set<std::string>& valued() {   // options that take a number
  static const std::set<std::string> s = {"--batch", "--lr", "--seed", "--snapshot-every", "--log-every", "--retries", "--reattach", "--rescan", "--microbatches", "--dp", "--grow-max-layers", "--grow-every", "--grow-free", "--grow-gain", "--repair-every", "--split-balance", "--split-every"};
  return s;
}
inline const std::set<std::string>& bare() { static const std::set<std::string> s = {"--grow", "--no-grow", "--no-chain", "--no-yield"}; return s; }

inline std::vector<std::string> split(const std::string& args) { std::istringstream is(args); std::vector<std::string> v; std::string t; while (is >> t) v.push_back(t); return v; }

// Is `args` a list of options a standing run may be given? (No --steps: it is always a standing run; no --data: its corpus is the one that lives in the swarm; nothing that names a file.)
inline bool valid(const std::string& args, std::string& why) {
  if (args.size() > 300) { why = "too long"; return false; }
  const auto t = split(args);
  for (size_t i = 0; i < t.size(); i++) {
    if (bare().count(t[i])) continue;
    if (valued().count(t[i])) {
      if (t[i] == "--dp" && i + 1 < t.size() && t[i + 1] == "auto") { i++; continue; }   // --dp auto: as many complete copies of the model as there are
      if (i + 1 >= t.size() || t[i + 1].find_first_not_of("0123456789.eE+-") != std::string::npos) { why = t[i] + " needs a number"; return false; }
      i++; continue;
    }
    std::string ok; for (auto& o : valued()) ok += " " + o; for (auto& o : bare()) ok += " " + o;
    why = "'" + t[i] + "' is not an option of a standing run (allowed:" + ok + ")"; return false;
  }
  return true;
}
inline std::string normalize(const std::string& args) { std::string o; for (auto& t : split(args)) o += (o.empty() ? "" : " ") + t; return o; }

}  // namespace swarm::intent
