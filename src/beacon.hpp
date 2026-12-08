// LAN discovery. The leader announces itself on the local network every 2 seconds (UDP multicast, plus broadcast as a fallback), so a node or
// a command-line tool finds the swarm without being told an address. The announcement only INTRODUCES; it carries no authority.
//   SYNCZERO1 <swarm id> <name> <term> <control host> <control port> <http host> <http port>
// SYNCZERO_BEACON_PORT changes the UDP port (tests, or two independent swarms on one network), SYNCZERO_BEACON=off disables it.
#pragma once
#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include "sock.hpp"
#include "net.hpp"

namespace swarm::beacon {

// There is ONE swarm (docs/DESIGN.md, "One swarm, one model"): what is announced is where its leader is. swarm_id is not a name to choose by but the swarm's identity, so that a node
// directory never joins a different swarm by mistake and a restarted master recognises its own leader.
struct Info { std::string swarm_id, ctl_host, http_host; int ctl_port = 0, http_port = 0; unsigned long term = 0; };

inline int port() { const char* e = getenv("SYNCZERO_BEACON_PORT"); return e && atoi(e) > 0 ? atoi(e) : 47099; }
inline bool disabled() { const char* e = getenv("SYNCZERO_BEACON"); return e && std::string(e) == "off"; }
constexpr const char* kGroup = "239.255.42.99";

// A leader that advertises its PUBLIC address announces that on the local network too; a computer on the same network must not go out through the router and back in ("hairpin"): it takes the address the announcement came
// from. Only when the announced address is public and the sender is on a private network (so it is this network's own leader).
inline void lan_view(Info& i, const sockaddr_in& from) {
  char b[INET_ADDRSTRLEN] = ""; if (!inet_ntop(AF_INET, &from.sin_addr, b, sizeof b)) return; const std::string src = b; if (src.empty() || !net::private_address(src) || net::private_address(i.ctl_host)) return;
  const std::string pub = i.ctl_host; i.ctl_host = src; if (i.http_host == pub) i.http_host = src;
}
inline std::string encode(const Info& i) {
  std::ostringstream o; o << "SYNCZERO2 " << i.swarm_id << ' ' << i.term << ' ' << i.ctl_host << ' ' << i.ctl_port << ' ' << i.http_host << ' ' << i.http_port;
  return o.str();
}
inline bool decode(const std::string& s, Info& i) {
  std::istringstream is(s); std::string magic;
  return (is >> magic >> i.swarm_id >> i.term >> i.ctl_host >> i.ctl_port >> i.http_host >> i.http_port) && magic == "SYNCZERO2";
}

// Sends `current()` every 2 s for as long as `keep_going()` is true. Meant to run in its own thread.
inline void announce(const std::function<Info()>& current, const std::function<bool()>& keep_going) {
  if (disabled()) return;
  int s = socket(AF_INET, SOCK_DGRAM, 0); if (s < 0) return;
  int one = 1, ttl = 1, loop = 1;
  sock::setopt(s, SOL_SOCKET, SO_BROADCAST, &one, sizeof one); sock::setopt(s, IPPROTO_IP, IP_MULTICAST_TTL, &ttl, sizeof ttl); sock::setopt(s, IPPROTO_IP, IP_MULTICAST_LOOP, &loop, sizeof loop);
  const std::string ifa = net::local_address_towards("8.8.8.8", 53);   // the interface that has a route out, if any
  in_addr ia{}; if (!ifa.empty() && inet_pton(AF_INET, ifa.c_str(), &ia) == 1) sock::setopt(s, IPPROTO_IP, IP_MULTICAST_IF, &ia, sizeof ia);
  sockaddr_in g{}, b{}; g.sin_family = b.sin_family = AF_INET; g.sin_port = b.sin_port = htons(port());
  inet_pton(AF_INET, kGroup, &g.sin_addr); b.sin_addr.s_addr = htonl(INADDR_BROADCAST);
  while (keep_going()) {
    const std::string m = encode(current());
    sendto(s, m.data(), m.size(), 0, (sockaddr*)&g, sizeof g); sendto(s, m.data(), m.size(), 0, (sockaddr*)&b, sizeof b);
    std::this_thread::sleep_for(std::chrono::seconds(2));
  }
  sock::close(s);
}

// Listens for up to `seconds`; returns one entry per swarm (its newest term). With `early`, returns shortly after the first announcement.
// Every announcement heard in `seconds` (discover() keeps one per swarm: the newest term). Two masters of one swarm can announce at the same time.
inline std::vector<Info> discover_all(double seconds) {
  std::vector<Info> v; if (disabled()) return v;
  int s = socket(AF_INET, SOCK_DGRAM, 0); if (s < 0) return v;
  int one = 1; sock::setopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one); sock::reuse_port(s);
  sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(port()); a.sin_addr.s_addr = htonl(INADDR_ANY);
  if (bind(s, (sockaddr*)&a, sizeof a) < 0) { sock::close(s); return v; }
  ip_mreq mr{}; inet_pton(AF_INET, kGroup, &mr.imr_multiaddr); mr.imr_interface.s_addr = htonl(INADDR_ANY);
  sock::setopt(s, IPPROTO_IP, IP_ADD_MEMBERSHIP, &mr, sizeof mr);
  sock::set_timeout_ms(s, 200);
  const auto end = std::chrono::steady_clock::now() + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(seconds));
  while (std::chrono::steady_clock::now() < end) {
    char buf[512]; sockaddr_in from{}; socklen_t fl = sizeof from; ssize_t n = recvfrom(s, buf, sizeof buf - 1, 0, (sockaddr*)&from, &fl); if (n <= 0) continue; buf[n] = 0;
    Info i; if (!decode(buf, i)) continue; lan_view(i, from);
    bool seen = false; for (auto& o : v) if (o.swarm_id == i.swarm_id && o.ctl_host == i.ctl_host && o.ctl_port == i.ctl_port) { o = i; seen = true; }
    if (!seen) v.push_back(i);
  }
  sock::close(s); return v;
}

inline std::vector<Info> discover(double seconds, bool early = true) {
  std::map<std::string, Info> found; if (disabled()) return {};
  int s = socket(AF_INET, SOCK_DGRAM, 0); if (s < 0) return {};
  int one = 1; sock::setopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one); sock::reuse_port(s);
  sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(port()); a.sin_addr.s_addr = htonl(INADDR_ANY);
  if (bind(s, (sockaddr*)&a, sizeof a) < 0) { sock::close(s); return {}; }
  ip_mreq mr{}; inet_pton(AF_INET, kGroup, &mr.imr_multiaddr); mr.imr_interface.s_addr = htonl(INADDR_ANY);
  sock::setopt(s, IPPROTO_IP, IP_ADD_MEMBERSHIP, &mr, sizeof mr);
  const std::string ifa = net::local_address_towards("8.8.8.8", 53);
  if (!ifa.empty() && inet_pton(AF_INET, ifa.c_str(), &mr.imr_interface) == 1) sock::setopt(s, IPPROTO_IP, IP_ADD_MEMBERSHIP, &mr, sizeof mr);   // also on the interface with the route
  sock::set_timeout_ms(s, 200);
  auto t0 = std::chrono::steady_clock::now(), end = t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(seconds)), first = end;
  while (std::chrono::steady_clock::now() < std::min(end, first)) {
    char buf[512]; sockaddr_in from{}; socklen_t fl = sizeof from; ssize_t n = recvfrom(s, buf, sizeof buf - 1, 0, (sockaddr*)&from, &fl); if (n <= 0) continue; buf[n] = 0;
    Info i; if (!decode(buf, i)) continue; lan_view(i, from);
    if (found.empty() && early) first = std::chrono::steady_clock::now() + std::chrono::milliseconds(700);   // a moment to hear about other swarms too
    auto it = found.find(i.swarm_id); if (it == found.end() || i.term >= it->second.term) found[i.swarm_id] = i;
  }
  sock::close(s);
  std::vector<Info> v; for (auto& [id, i] : found) v.push_back(i); return v;
}

}  // namespace swarm::beacon
