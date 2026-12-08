// WHERE A NEW NODE LOOKS FOR THE SWARM (docs/ZERO-CONFIG.md). A computer that is simply started knows nobody; it tries, in this order:
//   1. the swarm that announces itself on the local network (src/beacon.hpp)
//   2. the SEEDS: the owner's own list (SYNCZERO_SEEDS, comma separated; ~/.synczero/seeds.txt, one per line), then the seeds built into this program (kBuiltin below)
//   3. the PEERS: nodes of the swarm that were reachable from outside the last time this computer was part of it (~/.synczero/peers.txt, kept up to date by every node)
// An entry is HOST (the leader's API port 7080 is assumed), HOST:PORT (a node or a leader) or a synczero://HOST:PORT/KEY link (the key pins the swarm's owner: nobody else can pose as the seed).
// A node never CREATES a swarm on its own: only the seed (the node that holds the owner's key, `synczero node --new`) does, so a laptop that cannot reach anybody waits and tries again.
#pragma once
#include <algorithm>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#include "auth.hpp"

namespace swarm::seeds {

// The seeds built into this program: the owner's Raspberry Pi on the home network, and the same computer from the internet (its static address and the forwarded node port). Once the seed's owner key is known its
// synczero:// link replaces the second entry (the key pins the owner: nobody else can pose as the seed). Every other node that is always on and reachable from outside is found through the peers list.
inline std::vector<std::string> builtin() { return {"10.0.0.200", "76.103.39.114:7100"}; }   // (the Pi on the home network, then the same computer from the internet: the node port 7100 the router forwards)

inline std::string dir() { return auth::home_dir() + "/.synczero"; }
inline std::string user_file() { return dir() + "/seeds.txt"; }
inline std::string peers_file() { return dir() + "/peers.txt"; }

inline std::string trim(std::string s) { const size_t a = s.find_first_not_of(" \t\r\n"); if (a == std::string::npos) return ""; const size_t b = s.find_last_not_of(" \t\r\n"); return s.substr(a, b - a + 1); }
inline std::vector<std::string> read_lines(const std::string& path) {
  std::vector<std::string> v; std::ifstream f(path); std::string l; while (std::getline(f, l)) { l = trim(l.substr(0, l.find('#'))); if (!l.empty()) v.push_back(l); } return v;
}
inline std::vector<std::string> split_commas(const std::string& s) { std::vector<std::string> v; std::string cur; for (char c : s + ",") { if (c == ',' || c == ' ' || c == '\n') { if (!cur.empty()) v.push_back(cur); cur.clear(); } else cur += c; } return v; }

// The order to try: the owner's own (environment, then file), the built-in seeds, then the peers - without repeats.
inline std::vector<std::string> candidates() {
  std::vector<std::string> all; if (const char* e = getenv("SYNCZERO_SEEDS")) for (auto& s : split_commas(e)) all.push_back(s);
  for (auto& s : read_lines(user_file())) all.push_back(s); for (auto& s : builtin()) all.push_back(s); for (auto& s : read_lines(peers_file())) all.push_back(s);
  std::vector<std::string> out; std::set<std::string> seen; for (auto& s : all) if (seen.insert(s).second) out.push_back(s); return out;
}
// The nodes to remember (at most 16, the newest list replaces the old one).
inline void save_peers(const std::vector<std::string>& v) {
  std::error_code ec; std::filesystem::create_directories(dir(), ec); const std::string tmp = peers_file() + ".tmp";
  { std::ofstream f(tmp); f << "# nodes of the swarm that can be reached from outside: where a new start of this computer looks when no seed answers (kept up to date by the node)\n"; size_t n = 0; for (auto& s : v) { if (++n > 16) break; f << s << "\n"; } }
  std::filesystem::rename(tmp, peers_file(), ec);
}
inline bool add_user_seed(const std::string& s) { auto cur = read_lines(user_file()); if (std::find(cur.begin(), cur.end(), s) != cur.end()) return false; std::error_code ec; std::filesystem::create_directories(dir(), ec); std::ofstream f(user_file(), std::ios::app); f << s << "\n"; return true; }
inline bool remove_user_seed(const std::string& s) {
  auto cur = read_lines(user_file()); const size_t n = cur.size(); cur.erase(std::remove(cur.begin(), cur.end(), s), cur.end()); if (cur.size() == n) return false;
  std::ofstream f(user_file(), std::ios::trunc); for (auto& l : cur) f << l << "\n"; return true;
}
// "host" of an entry (for a reachability check before anything slower is tried): "10.0.0.200", "seed.example.org:7100", "synczero://1.2.3.4:7100/KEY" -> host and port (the API port 7080 for a bare host)
inline bool host_port(const std::string& entry, std::string& host, int& port) {
  std::string e = entry; if (e.rfind("synczero://", 0) == 0) { e = e.substr(11); const size_t sl = e.find('/'); if (sl != std::string::npos) e = e.substr(0, sl); }
  const size_t c = e.rfind(':'); if (c == std::string::npos) { host = e; port = 7080; } else { host = e.substr(0, c); port = atoi(e.c_str() + c + 1); } return !host.empty() && port > 0;
}

}  // namespace swarm::seeds
