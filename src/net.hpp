// Tiny TCP toolkit: blocking sockets with timeouts and a line+payload message framing.
//   message = "<text line>[ #<n>]\n" followed by n raw payload bytes
#pragma once
#include "sock.hpp"
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <atomic>
#include <cstring>
#include <functional>
#include <chrono>
#include <map>
#include <mutex>
#include <memory>
#include <string>
#include "secure.hpp"


namespace swarm::net {
// The ports a leader listens on by default: 7000 (control) and 7080 (HTTP API). SYNCZERO_CTL_PORT / SYNCZERO_HTTP_PORT change them, so that two swarms (a long run and a test) can share a machine.
inline int env_port(const char* name, int dflt) { const char* e = getenv(name); const int v = e ? atoi(e) : 0; return v > 0 && v < 65536 ? v : dflt; }
inline int default_ctl_port() { return env_port("SYNCZERO_CTL_PORT", 7000); }
inline int default_http_port() { return env_port("SYNCZERO_HTTP_PORT", 7080); }

inline void nodelay(int fd) { int one = 1; sock::setopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one); }  // small RPCs must not wait for delayed ACKs
inline void set_timeout(int fd, int ms) { sock::set_timeout_ms(fd, ms); }   // (seconds and microseconds on Linux, a number of milliseconds on Windows: sock.hpp)
// A node reaches ITS OWN advertised address directly: many home routers do not carry a connection from inside the network back to the router's own public address ("hairpin"), and a seed that advertises its public address would
// otherwise fail to talk to itself (its trainer, its browser door, its corpus feed). The node sets SYNCZERO_SELF_ADDR to what it advertises; its child processes inherit it.
inline std::string self_addr_file() { const char* h = getenv("HOME"); if (!h || !*h) h = getenv("USERPROFILE"); return h && *h ? std::string(h) + "/.synczero/self-addr" : std::string(); }
inline std::string self_route(const std::string& host) {   // (the environment for the node and its children; the file for every other command typed on the same machine)
  const char* e = getenv("SYNCZERO_SELF_ADDR"); if (e && *e) return host == e ? std::string("127.0.0.1") : host;
  static const std::string fromfile = [] { std::string a; const std::string f = self_addr_file(); if (!f.empty()) { FILE* fp = fopen(f.c_str(), "r"); if (fp) { char b[128] = ""; if (fgets(b, sizeof b, fp)) a = b; fclose(fp); } } while (!a.empty() && (a.back() == '\n' || a.back() == '\r' || a.back() == ' ')) a.pop_back(); return a; }();
  return !fromfile.empty() && host == fromfile ? std::string("127.0.0.1") : host;
}
inline int dial_tcp(const std::string& host, int port, int timeout_ms) {
  addrinfo hints{}, *res = nullptr; hints.ai_family = AF_INET; hints.ai_socktype = SOCK_STREAM;
  if (getaddrinfo(self_route(host).c_str(), std::to_string(port).c_str(), &hints, &res) || !res) return -1;
  int fd = socket(res->ai_family, res->ai_socktype, 0);
  sock::set_nonblocking(fd, true);
  int r = connect(fd, res->ai_addr, res->ai_addrlen), err = 0;
  if (r < 0 && sock::connect_pending()) {
    pollfd p{}; p.fd = fd; p.events = POLLOUT;
    if (sock::poll(&p, 1, timeout_ms) <= 0) err = 1;
    else err = sock::pending_error(fd);
  } else if (r < 0) err = 1;
  freeaddrinfo(res);
  if (err) { sock::close(fd); return -1; }
  sock::set_nonblocking(fd, false); set_timeout(fd, 10000); return fd;
}
inline int listen_on(const std::string& host, int port) {
  int s = socket(AF_INET, SOCK_STREAM, 0), one = 1;
  sock::setopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(port);
  if (inet_pton(AF_INET, host.c_str(), &a.sin_addr) != 1) a.sin_addr.s_addr = INADDR_ANY;
  if (bind(s, (sockaddr*)&a, sizeof a) < 0 || listen(s, 64) < 0) { sock::close(s); return -1; }
  return s;
}

// 128 random bits as 32 hex characters (/dev/urandom, falling back to std::random_device): node identities, swarm identities.
inline std::string random_id() {
  unsigned char b[16]; size_t got = os::random_bytes(b, 16) ? 16 : 0;
  if (got != 16) { std::random_device rd; for (auto& x : b) x = (unsigned char)rd(); }
  char h[33]; for (int i = 0; i < 16; i++) snprintf(h + 2 * i, 3, "%02x", b[i]); return h;
}
// The port a bound socket really listens on (after listen_on(host, 0) the OS has chosen one).
inline int bound_port(int fd) { sockaddr_in a{}; socklen_t l = sizeof a; return getsockname(fd, (sockaddr*)&a, &l) == 0 ? ntohs(a.sin_port) : -1; }
// The local IPv4 address this machine would use to reach host:port ("" if there is no route). A UDP connect sends no packet.
inline std::string local_address_towards(const std::string& host, int port) {
  addrinfo hints{}, *res = nullptr; hints.ai_family = AF_INET; hints.ai_socktype = SOCK_DGRAM;
  if (getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &res) || !res) return "";
  std::string out; int s = socket(AF_INET, SOCK_DGRAM, 0);
  if (s >= 0 && connect(s, res->ai_addr, res->ai_addrlen) == 0) { sockaddr_in a{}; socklen_t l = sizeof a; char b[INET_ADDRSTRLEN]; if (getsockname(s, (sockaddr*)&a, &l) == 0 && inet_ntop(AF_INET, &a.sin_addr, b, sizeof b)) out = b; }
  if (s >= 0) sock::close(s);
  freeaddrinfo(res); return out;
}
// How a node identity is shown to people. Workers get a random 128-bit ID (32 hex characters) that nobody wants to read in a table:
// show its first 8 characters. Nodes started with an explicit --name are shown as they are. The full ID stays the key everywhere else.
inline bool is_node_id(const std::string& id) { return id.size() == 32 && std::all_of(id.begin(), id.end(), [](unsigned char c) { return std::isxdigit(c); }); }
inline std::string disp(const std::string& id) { return is_node_id(id) ? id.substr(0, 8) : id; }

// ---- the secure channel on a connection (src/secure.hpp, docs/DESIGN.md "Over the internet") --------------------------------------------------------------------------------------------
// A connection that has run the Noise XX handshake carries ENCRYPTED, authenticated records and knows who is at the other end (Conn::peer: the peer's Ed25519 identity key, hex). Everything above - recv_msg,
// send_msg, rpc, every handler - is unchanged: Conn::fill and Conn::write do the records. Policy: a connection to or from a loopback address stays plain text (the same machine: nothing to protect on the
// wire, and encryption would cost CPU for nothing); every other connection between nodes is secure, and a node refuses a plain-text caller that does not come from loopback.
// SYNCZERO_SECURE=always makes loopback secure too (the tests do that); =never switches it off (nobody should).
inline bool recv_fd(int fd, void* p, size_t n) { char* c = (char*)p; while (n) { ssize_t r = sock::recv(fd, c, n, 0); if (r <= 0) return false; c += r; n -= (size_t)r; } return true; }
inline bool send_fd(int fd, const char* p, size_t n) { while (n) { ssize_t r = sock::send(fd, p, n, sock::kNoSignal); if (r <= 0) return false; p += r; n -= (size_t)r; } return true; }
using Identity = secure::StaticIdentity;   // the X25519 key of this process, certified by an Ed25519 identity (signed once, here: not on every connection)
inline Identity& identity() {   // a process that has not been given a key (a command, a test) speaks with a fresh one of its own
  static Identity id = [] { uint8_t xs[32]; crypto::random_bytes(xs, 32); crypto::KeyPair k = crypto::KeyPair::generate(); return Identity(xs, k.seed, k.pk); }();
  return id;
}
inline void set_identity(const crypto::KeyPair& k) { Identity& i = identity(); i = Identity(i.xs, k.seed, k.pk); }   // a node speaks with its own key (call before the first connection)
// Who may use the HTTP API of a leader or a node (src/server.hpp, src/gateway.hpp). The API port is also where OTHER NODES fetch what they need (the swarm's status, a release, the tokenizer), so it may have to be reachable from the
// internet - and the dashboard and the chat API are on the same port. So: from this machine and from private addresses (127/8, 10/8, 172.16/12, 192.168/16, 169.254/16: your own network) everything is served; from anywhere
// else only what a node or the owner's tools need: GET /status, /health, /update, /tokenizer, /data/manifest, POST /data/holders and /admin/* (every admin call is signed with the owner's key and checked by the leader).
// The dashboard (/ui), the chat API (/v1/*), /metrics and /status/full stay local. SYNCZERO_API_PUBLIC=open serves everything to everybody (a public chat).
inline bool private_address(const std::string& ip) {
  unsigned a = 0, b = 0, c = 0, d = 0; if (sscanf(ip.c_str(), "%u.%u.%u.%u", &a, &b, &c, &d) != 4) return ip.empty() || ip == "::1";
  return a == 127 || a == 10 || (a == 172 && b >= 16 && b <= 31) || (a == 192 && b == 168) || (a == 169 && b == 254);
}
inline bool valid_web_id(const std::string& s) { if (s.size() < 8 || s.size() > 64) return false; for (char c : s) if (!isalnum((unsigned char)c) && c != '_' && c != '-') return false; return true; }   // a browser's account ID (random, kept in the browser)
inline bool api_public_ok(const std::string& ip, const std::string& method, std::string path) {
  if (private_address(ip)) return true; const char* e = getenv("SYNCZERO_API_PUBLIC"); if (e && std::string(e) == "open") return true;
  const size_t q = path.find('?'); if (q != std::string::npos) path.resize(q);
  if (method == "GET" && (path == "/ui" || path == "/")) { const char* u = getenv("SYNCZERO_UI_PUBLIC"); return !(u && std::string(u) == "off"); }   // the dashboard page: it only reads /status (public already); its chat box is not public
  if (method == "GET") return path == "/status" || path == "/health" || path == "/update" || path == "/tokenizer" || path == "/data/manifest" || path == "/data/expertmap" || path == "/account";
  if (method == "POST") return path == "/data/holders" || path.rfind("/admin/", 0) == 0;
  return false;
}
// With the headers: a request that carries a browser account (X-Swarm-Web: the ID) may ask the model from anywhere - it is paid from that account, which holds only what it earned (src/accounts.hpp).
inline bool api_public_ok(const std::string& ip, const std::string& method, std::string path, const std::map<std::string, std::string>& hdr) {
  if (api_public_ok(ip, method, path)) return true; const size_t q = path.find('?'); if (q != std::string::npos) path.resize(q);
  if (method == "POST" && path == "/v1/messages") { auto it = hdr.find("x-swarm-web"); return it != hdr.end() && valid_web_id(it->second); }
  return false;
}
inline bool is_loopback(const std::string& host) { return host == "localhost" || host.rfind("127.", 0) == 0; }
inline const char* secure_mode() { static const char* m = [] { const char* e = getenv("SYNCZERO_SECURE"); return e && *e ? e : "auto"; }(); return m; }
inline bool want_secure(const std::string& host) { const std::string m = secure_mode(); return m == "always" || (m != "never" && !is_loopback(host)); }
inline bool peer_is_loopback(int fd) { sockaddr_in a{}; socklen_t l = sizeof a; return getpeername(fd, (sockaddr*)&a, &l) == 0 && a.sin_family == AF_INET && (ntohl(a.sin_addr.s_addr) >> 24) == 127; }
// ---- nodes that cannot be reached directly (behind a NAT or a firewall): docs/DESIGN.md, "Over the internet"; src/relay.hpp holds the other end ----------------------------------------------------
// Such a node keeps a connection OUT to a relay (any node with a public address) and tells everybody its address as r!<relay host>!<relay port>!<its public key, hex>. Everything that dials an address - every
// rpc, whoever makes it - goes through dial(): for an address like that it asks the relay for a connection to the key, and the relay splices it to one the node opens outwards. The bytes of that connection
// belong to the two ends: the secure channel runs through it, and the caller checks that the key at the other end is the one in the address (so the relay can neither read nor impersonate).
inline constexpr char kRelayMagic[] = "SWRMRLY1";   // what a request to a relay starts with (a plain-text line follows: CONNECT <key> or ACCEPT <token>)
inline std::string relay_address(const std::string& rhost, int rport, const std::string& pk) { return "r!" + rhost + "!" + std::to_string(rport) + "!" + pk; }
inline bool relayed(const std::string& host) { return host.size() > 2 && host[0] == 'r' && host[1] == '!'; }
inline bool relay_parts(const std::string& host, std::string& rhost, int& rport, std::string& pk) {
  if (!relayed(host)) return false; const size_t a = host.find('!', 2), b = a == std::string::npos ? a : host.find('!', a + 1); if (b == std::string::npos) return false;
  rhost = host.substr(2, a - 2); rport = atoi(host.substr(a + 1, b - a - 1).c_str()); pk = host.substr(b + 1);
  if (rhost.empty() || rport <= 0 || rport > 65535 || pk.size() != 64) return false; for (char ch : pk) if (!isxdigit((unsigned char)ch)) return false; return true;
}
inline bool read_line_fd(int fd, std::string& out, size_t max = 200) { out.clear(); char ch; while (out.size() < max) { if (recv(fd, &ch, 1, 0) != 1) return false; if (ch == '\n') return true; out += ch; } return false; }   // (one byte at a time: nothing after the line is consumed)
// ---- hole punching (docs/DESIGN.md, "Joining without a relay"): TCP simultaneous open, with the relay as the go-between. OFF unless SYNCZERO_PUNCH=1 (--punch): it has been tried on loopback only, never through a real NAT.
// Both ends have a connection to the relay from some local port; the relay tells each the OTHER's address as it saw it (what a STUN server does). Then each end listens on that same local port and connects from it to the other's
// address, at the same moment: a router that keeps one external port for one local port (most home routers) lets the two SYNs through, and a direct connection exists. The secure channel runs over it as over any other.
inline bool punch_enabled() { static const bool v = [] { const char* e = getenv("SYNCZERO_PUNCH"); return e && *e && std::string(e) != "0"; }(); return v; }
#ifndef _WIN32
inline int reuse_socket(int port, int* bound = nullptr) {   // a TCP socket on `port` (0: any) that other sockets may share the port with
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0); if (fd < 0) return -1; sock::reuse_addr(fd); sock::reuse_port(fd);
  sockaddr_in a{}; a.sin_family = AF_INET; a.sin_addr.s_addr = htonl(INADDR_ANY); a.sin_port = htons((uint16_t)port);
  if (::bind(fd, (sockaddr*)&a, sizeof a) != 0) { ::close(fd); return -1; }
  if (bound) { socklen_t n = sizeof a; getsockname(fd, (sockaddr*)&a, &n); *bound = ntohs(a.sin_port); } return fd;
}
inline std::string peer_endpoint(int fd) { sockaddr_in a{}; socklen_t n = sizeof a; if (getpeername(fd, (sockaddr*)&a, &n) != 0) return ""; char b[INET_ADDRSTRLEN]; if (!inet_ntop(AF_INET, &a.sin_addr, b, sizeof b)) return ""; return std::string(b) + ":" + std::to_string(ntohs(a.sin_port)); }
// Listens on `local_port` and connects from it to `peer` ("ip:port") again and again for up to total_ms; on_fd gets every connection that comes up (accepted or made); returns after the first one when `first_only`.
inline int punch_race(int local_port, const std::string& peer, int total_ms, bool first_only, const std::function<void(int)>& on_fd) {
  const size_t c = peer.rfind(':'); if (c == std::string::npos) return -1; sockaddr_in pa{}; pa.sin_family = AF_INET; pa.sin_port = htons((uint16_t)atoi(peer.c_str() + c + 1)); if (inet_pton(AF_INET, peer.substr(0, c).c_str(), &pa.sin_addr) != 1) return -1;
  const int L = reuse_socket(local_port); if (L < 0) return -1; ::listen(L, 4); sock::set_nonblocking(L, true);
  const auto t0 = std::chrono::steady_clock::now(); auto elapsed = [&] { return (int)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count(); };
  int got = -1, n = 0;
  while (elapsed() < total_ms && !(first_only && got >= 0)) {
    const int cs = reuse_socket(local_port); int cfd = -1;
    if (cs >= 0) { sock::set_nonblocking(cs, true); const int r = ::connect(cs, (sockaddr*)&pa, sizeof pa); if (r == 0 || (r < 0 && sock::connect_pending())) cfd = cs; else ::close(cs); }
    const int until = std::min(total_ms, elapsed() + 250);
    while (elapsed() < until && !(first_only && got >= 0)) {
      pollfd ps[2]; int np = 0; ps[np++] = sock::make_poll(L, POLLIN); if (cfd >= 0) ps[np++] = sock::make_poll(cfd, POLLOUT);
      if (sock::poll(ps, np, 50) <= 0) continue;
      if (ps[0].revents & POLLIN) { const int a = ::accept(L, nullptr, nullptr); if (a >= 0) { sock::set_nonblocking(a, false); n++; if (got < 0) got = a; on_fd(a); } }
      if (np == 2 && (ps[1].revents & (POLLOUT | POLLERR | POLLHUP))) { if (sock::pending_error(cfd) == 0 && (ps[1].revents & POLLOUT)) { sock::set_nonblocking(cfd, false); n++; if (got < 0) got = cfd; on_fd(cfd); cfd = -1; } else { ::close(cfd); cfd = -1; } }
    }
    if (cfd >= 0) ::close(cfd);
  }
  ::close(L); return got;
}
// The caller's side: ask the relay for the node's address, race, return a connected socket (or -1). Remembers a failure for ten minutes (a peer that cannot be punched is not tried on every call).
inline int try_punch(const std::string& rh, int rp, const std::string& pk) {
  static std::mutex mu; static std::map<std::string, double> failed;
  const double now_s = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  { std::lock_guard<std::mutex> lk(mu); auto it = failed.find(pk); if (it != failed.end() && now_s < it->second) return -1; }
  int pa = 0; const int s0 = reuse_socket(0, &pa); if (s0 < 0) return -1;
  sockaddr_in ra{}; ra.sin_family = AF_INET; ra.sin_port = htons((uint16_t)rp); addrinfo hints{}, *res = nullptr; hints.ai_family = AF_INET; hints.ai_socktype = SOCK_STREAM;
  bool ok = getaddrinfo(rh.c_str(), nullptr, &hints, &res) == 0 && res; if (ok) { ra.sin_addr = ((sockaddr_in*)res->ai_addr)->sin_addr; freeaddrinfo(res); }
  std::string peer;
  if (ok) { set_timeout(s0, 5000); ok = ::connect(s0, (sockaddr*)&ra, sizeof ra) == 0; }
  if (ok) { const std::string req = std::string(kRelayMagic) + " PUNCH " + pk + "\n"; std::string ln; ok = send_fd(s0, req.data(), req.size()) && read_line_fd(s0, ln) && ln.rfind("PEER ", 0) == 0; if (ok) peer = ln.substr(5); }
  int fd = -1; if (ok) fd = punch_race(pa, peer, 2500, true, [](int) {});
  ::close(s0);
  if (fd < 0) { std::lock_guard<std::mutex> lk(mu); failed[pk] = now_s + 600; }
  return fd;
}
#else
inline std::string peer_endpoint(int) { return ""; }
inline int punch_race(int, const std::string&, int, bool, const std::function<void(int)>&) { return -1; }
inline int try_punch(const std::string&, int, const std::string&) { return -1; }
#endif

inline int dial(const std::string& host, int port, int timeout_ms) {
  if (!relayed(host)) return dial_tcp(host, port, timeout_ms);
  std::string rh, pk; int rp = 0; if (!relay_parts(host, rh, rp, pk)) return -1;
  if (punch_enabled()) { const int pf = try_punch(rh, rp, pk); if (pf >= 0) { set_timeout(pf, 10000); return pf; } }   // a direct connection if the two routers allow it
  int fd = dial_tcp(rh, rp, timeout_ms); if (fd < 0) return -1;
  set_timeout(fd, 3 * timeout_ms + 2000);   // the relay asks the node to open its side first: a few round trips more than a direct connection
  const std::string req = std::string(kRelayMagic) + " CONNECT " + pk + "\n"; std::string ln;
  if (!send_fd(fd, req.data(), req.size()) || !read_line_fd(fd, ln) || ln != "OK") { ::close(fd); return -1; }
  set_timeout(fd, 10000); return fd;
}
inline std::atomic<unsigned long long> secure_conns{0}, plain_conns{0};   // connections this process has accepted / opened, by kind (for tests and diagnostics)

struct Conn {  // owns the fd
  int fd; std::string buf; std::unique_ptr<secure::Transport> sec; std::string peer;   // sec: the keys, once a secure handshake has run on this connection; peer: the peer's identity key (hex) then
  explicit Conn(int f) : fd(f) { nodelay(f); }
  Conn(const Conn&) = delete;
  ~Conn() { if (fd >= 0) sock::close(fd); }
  bool fill() {
    if (sec) {   // one record: [2 bytes length][ciphertext + tag]
      uint8_t l2[2]; if (!recv_fd(fd, l2, 2)) return false; const size_t n = ((size_t)l2[0] << 8) | l2[1]; if (n < 16) return false;
      std::string body(n, '\0'); if (!recv_fd(fd, &body[0], n)) return false; std::string pt; if (!sec->open(l2, (const uint8_t*)body.data(), n, pt)) return false; buf += pt; return true;
    }
    char t[65536]; ssize_t n = sock::recv(fd, t, sizeof t, 0); if (n <= 0) return false; buf.append(t, n); return true;
  }
  bool line(std::string& out) {
    size_t p;
    while ((p = buf.find('\n')) == std::string::npos) if (!fill() || buf.size() > (1 << 20)) return false;
    out = buf.substr(0, p); buf.erase(0, p + 1); if (!out.empty() && out.back() == '\r') out.pop_back(); return true;
  }
  bool exact(std::string& out, size_t n) { while (buf.size() < n) if (!fill()) return false; out = buf.substr(0, n); buf.erase(0, n); return true; }
  bool write(const std::string& s) {
    if (sec) { for (size_t o = 0; o < s.size(); o += secure::Transport::kMaxPlain) { const std::string rec = sec->seal((const uint8_t*)s.data() + o, std::min(secure::Transport::kMaxPlain, s.size() - o)); if (!send_fd(fd, rec.data(), rec.size())) return false; } return true; }
    for (size_t o = 0; o < s.size();) { ssize_t n = sock::send(fd, s.data() + o, s.size() - o, sock::kNoSignal); if (n <= 0) return false; o += n; }
    return true;
  }
};
inline bool frame_send(int fd, const std::string& m, bool magic = false) { std::string f = magic ? "SWRMSEC1" : ""; f += (char)(m.size() >> 8); f += (char)(m.size() & 255); f += m; return send_fd(fd, f.data(), f.size()); }
inline bool frame_recv(int fd, std::string& m) { uint8_t l[2]; if (!recv_fd(fd, l, 2)) return false; const size_t n = ((size_t)l[0] << 8) | l[1]; if (n > 1024) return false; m.assign(n, '\0'); return n == 0 || recv_fd(fd, &m[0], n); }
// The caller of a connection runs the handshake first: "SWRMSEC1" + message 1, <- message 2, message 3 ->; then every byte is a record. false: no handshake (the peer is not a node, or not who it should be).
inline bool secure_connect(Conn& c, const Identity* id = nullptr, const std::string& expect_peer = std::string()) {   // expect_peer: the identity key (hex) the other end must have, if the caller knows it
  const Identity& i = id ? *id : identity(); secure::Handshake H(true, i);
  if (!frame_send(c.fd, H.write1(), true)) return false;
  std::string m2; if (!frame_recv(c.fd, m2) || !H.read2(m2)) return false;
  if (!expect_peer.empty() && crypto::hex(H.peer_pk(), 32) != expect_peer) return false;   // not the node the address names: nothing more is said
  if (!frame_send(c.fd, H.write3())) return false;
  c.sec = std::make_unique<secure::Transport>(H.finish()); c.peer = crypto::hex(H.peer_pk(), 32); secure_conns++; return true;
}
// The one that accepts looks at the first bytes: the magic means a secure handshake; anything else is plain text (a command line), which is allowed only if allow_plain (from this machine). 0: refused or failed, 1: plain text, 2: secure.
inline int secure_accept(Conn& c, bool allow_plain, const Identity* id = nullptr) {
  static const char magic[] = "SWRMSEC1"; char pk[8]; size_t have = 0;
  for (int tries = 0; tries < 100; tries++) {   // peek until it is clear which it is (the receive timeout bounds a wait for the first byte)
    const ssize_t r = sock::recv(c.fd, pk, sizeof pk, MSG_PEEK); if (r <= 0) return 0; have = (size_t)r;
    if ((memcmp(pk, magic, have) != 0 && memcmp(pk, kRelayMagic, have) != 0) || have == 8) break;   // not the beginning of either magic, or all of one
    sock::sleep_us(2000);                                                                                // a few bytes of it: the rest is on its way
  }
  if (have == 8 && memcmp(pk, kRelayMagic, 8) == 0) { char eat[8]; if (!recv_fd(c.fd, eat, 8)) return 0; return 3; }   // 3: a request to a relay (the magic is consumed, the rest of the line is next)
  if (have == 8 && memcmp(pk, magic, 8) == 0) {
    char eat[8]; if (!recv_fd(c.fd, eat, 8)) return 0;
    const Identity& i = id ? *id : identity(); secure::Handshake H(false, i); std::string m1, m3;
    if (!frame_recv(c.fd, m1) || !H.read1(m1) || !frame_send(c.fd, H.write2()) || !frame_recv(c.fd, m3) || !H.read3(m3)) return 0;
    c.sec = std::make_unique<secure::Transport>(H.finish()); c.peer = crypto::hex(H.peer_pk(), 32); secure_conns++; return 2;
  }
  if (!allow_plain) { c.write("ERR secure: this node talks only over the secure channel (SWRMSEC1) to anyone who is not on this machine\n"); return 0; }
  plain_conns++; return 1;
}
inline int accept_kind(Conn& c) { return secure_accept(c, peer_is_loopback(c.fd) && std::string(secure_mode()) != "always"); }
inline bool accept_secure(Conn& c) { const int k = accept_kind(c); if (k == 3) { c.write("ERR relay: this port is not a relay\n"); return false; } return k != 0; }   // (the master's control port: not a relay)
inline bool send_msg(Conn& c, const std::string& line, const std::string& payload = {}) {
  std::string m = line; if (!payload.empty()) m += " #" + std::to_string(payload.size());
  m += '\n'; m += payload;  // one write: header and payload in the same segment(s)
  return c.write(m);
}
inline bool recv_msg(Conn& c, std::string& line, std::string& payload) {
  if (!c.line(line)) return false;
  payload.clear(); auto p = line.rfind(" #");
  if (p != std::string::npos) { size_t n = strtoul(line.c_str() + p + 2, nullptr, 10); line.resize(p); if (n && !c.exact(payload, n)) return false; }
  return true;
}
struct Reply { bool ok = false; std::string line, payload; };
inline std::atomic<unsigned long long> rpc_tx{0}, rpc_rx{0};   // bytes this process has sent / received through rpc() (the trainer reports them: how much it relays)
// ---- connection reuse (docs/DESIGN.md, "Over the internet"): a connection that carried a request and its answer stays open for the next one. A secure connection costs a handshake and, through a relay, a stream (a request to
// the relay, a connection the node opens outwards, a copy loop): the first relay demo needed 3,700 of them for a small corpus. The servers (worker, leader) answer many requests on one connection; a connection that has been idle for
// 20 s, or that the other end has closed, is not used again; at most four idle ones are kept per address. Only secure or relayed connections are kept (a plain loopback connection is cheap). SYNCZERO_NO_POOL=1 switches it off.
inline std::mutex& pool_mu() { static std::mutex m; return m; }
struct Pooled { std::unique_ptr<Conn> c; double t = 0; };
inline std::map<std::string, std::vector<Pooled>>& pool_map() { static auto* m = new std::map<std::string, std::vector<Pooled>>; return *m; }   // (never destroyed: connections are closed by the process ending)
inline double pool_now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
inline bool pool_enabled() { static const bool v = [] { const char* e = getenv("SYNCZERO_NO_POOL"); return !(e && *e && *e != '0'); }(); return v; }
inline std::atomic<unsigned long long> pool_hits{0}, pool_misses{0};   // requests that used a kept connection / opened a new one (tests, diagnostics)
inline std::unique_ptr<Conn> pool_take(const std::string& key) {
  std::lock_guard<std::mutex> lk(pool_mu()); auto& v = pool_map()[key]; const double t = pool_now();
  while (!v.empty()) { Pooled p = std::move(v.back()); v.pop_back(); if (t - p.t > 20.0) continue; pollfd pf{}; pf.fd = p.c->fd; pf.events = POLLIN; if (sock::poll(&pf, 1, 0) != 0) continue;   // (something to read on an idle connection: the other end has closed it)
    pool_hits++; return std::move(p.c); }
  return nullptr;
}
inline void pool_put(const std::string& key, std::unique_ptr<Conn> c) { std::lock_guard<std::mutex> lk(pool_mu()); auto& v = pool_map()[key]; if (v.size() < 4 && pool_map().size() < 4096) v.push_back({std::move(c), pool_now()}); }
inline Reply rpc(const std::string& host, int port, const std::string& line, const std::string* payload = nullptr, int connect_ms = 1000, int io_ms = 20000, const std::string& expect_key = std::string()) {   // expect_key: the identity key (hex) the node at host:port must have (a join link names the seed's), else the handshake fails
  const bool secure = want_secure(host), poolable = pool_enabled() && (secure || relayed(host)); const std::string key = host + ":" + std::to_string(port) + "/" + expect_key;
  for (int attempt = 0; attempt < 2; attempt++) {
    std::unique_ptr<Conn> cp; bool reused = false;
    if (poolable && attempt == 0) { cp = pool_take(key); reused = (bool)cp; }
    if (cp) set_timeout(cp->fd, io_ms);
    else {
      int fd = dial(host, port, connect_ms); if (fd < 0) return {false, "connect failed", ""};
      cp = std::make_unique<Conn>(fd); set_timeout(fd, io_ms); pool_misses++;
      if (secure) { std::string rh, pk; int rp = 0; relay_parts(host, rh, rp, pk); if (pk.empty()) pk = expect_key; if (!secure_connect(*cp, nullptr, pk)) return {false, "secure handshake failed", ""}; } else plain_conns++;   // (a relayed address names the key that must answer; so does a join link)
    }
    Conn& c = *cp;
    if (!send_msg(c, line, payload ? *payload : std::string())) { if (reused) continue; return {false, "send failed", ""}; }   // (a kept connection that broke before the request left: once more, on a new one - nothing was received on the other side)
    rpc_tx += line.size() + (payload ? payload->size() : 0);
    Reply r; if (!recv_msg(c, r.line, r.payload)) { r.line = "recv failed (error " + std::to_string(sock::last_error()) + ")"; return r; }   // (no retry here: the request may have been carried out)
    rpc_rx += r.line.size() + r.payload.size();
    r.ok = r.line.rfind("OK", 0) == 0;
    if (poolable && c.buf.empty()) pool_put(key, std::move(cp));
    return r;
  }
  return {false, "send failed", ""};
}

// What the last http_call of this thread got: the status line, or why there was none (for messages when a call fails).
inline std::string& last_http_status() { static thread_local std::string s; return s; }
// One blocking HTTP/1.1 request to "host:port"; returns the response body. Throws if the server cannot be reached.
inline std::string http_call(const std::string& hostport, const std::string& method, const std::string& path, const std::string& body = "", const std::string& extra_headers = "") {
  auto c = hostport.find(':'); if (c == std::string::npos) throw std::runtime_error("expected HOST:PORT, got '" + hostport + "'");
  int fd = dial(hostport.substr(0, c), atoi(hostport.c_str() + c + 1), 1500);
  if (fd < 0) throw std::runtime_error("cannot connect to " + hostport);
  Conn cn(fd); set_timeout(fd, 60000);
  const bool sent = cn.write(method + " " + path + " HTTP/1.1\r\nHost: x\r\n" + extra_headers + "Content-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body);
  const int werr = sent ? 0 : sock::last_error();
  while (cn.fill()) {}
  last_http_status() = cn.buf.empty() ? std::string(sent ? "request sent, then no data (socket error " : "request NOT sent (socket error ") + std::to_string(sent ? sock::last_error() : werr) + ")" : cn.buf.substr(0, std::min<size_t>(cn.buf.find('\r'), 60));
  auto p = cn.buf.find("\r\n\r\n"); std::string out = p == std::string::npos ? cn.buf : cn.buf.substr(p + 4);
  const size_t sp = cn.buf.find(' '); const int code = sp == std::string::npos ? 0 : atoi(cn.buf.c_str() + sp + 1);
  if (code == 401 || code == 403 || code == 429) {   // refused: say why (other error statuses carry a JSON body that callers read themselves)
    std::string msg = out; const size_t m = out.find("\"message\":\""); if (m != std::string::npos) { const size_t e = out.find('"', m + 11); msg = out.substr(m + 11, e == std::string::npos ? std::string::npos : e - m - 11); }
    throw std::runtime_error("HTTP " + std::to_string(code) + ": " + msg);
  }
  return out;
}

}  // namespace swarm::net
