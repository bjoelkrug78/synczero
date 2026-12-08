// The WEB DOOR of an islands coordinator: a plain HTTP listener through which a BROWSER is an island (web/helper.html + web/helper.wasm = the same training core as `synczero island`, built for WebAssembly).
//   GET  /helper (or /)      the page            GET /helper.wasm  the core
//   POST /h/hello            -> X-Line: "OK vocab d layers heads ctx ff version"; body: the tokenizer
//   GET  /h/text             -> a slice of the training text (the visitor trains on it: whoever opens the page can read it)
//   POST /h/pull             -> X-Line: "OK version"; body: the weights (float32)
//   POST /h/push             headers X-Base, X-Fmt (q8|f32), X-Tokens; body: the pseudo-gradient -> body: the coordinator's answer line
// Safeguards (this port may face the internet): an optional shared code (--web-code; sent as ?code= / X-Code), a limit on the body, a limit on connections and on pushes per address, and an update whose size
// is far out of line with the recent ones (or not a number) is refused before it reaches the outer step.
#pragma once
#include "geoip.hpp"
#include <atomic>
#include <cmath>
#include <deque>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include "islands.hpp"

namespace swarm::islands {

struct WebDoorOpts {
  std::string dir = "web", text, code; size_t max_body = 128u << 20, text_bytes = 2u << 20; int max_conn_per_ip = 24; double min_push_gap_s = 2.0; int outlier_x = 5; double max_tokens_per_s = 5000;   /* a browser may be credited at most this many training tokens per second since its last push (what it claims is capped) */ double active_s = 90;   // a helper counts as present for active_s seconds after its last hello, pull or push
  std::function<std::string(const std::string& part)> text_fn;   // where the training text comes from when `text` is empty: for a part ("all", "e3": the chunks that go to expert 3), cached 10 minutes
  std::function<std::string(const std::string& method, const std::string& path, const std::string& body, const std::string& web_id)> leader_fn;   // the leader's API on behalf of a browser account (its questions, its balance)
  std::function<std::string()> nodes_fn;   // the swarm's nodes that say where they are, as a JSON array [{"lat":..,"lon":..,"place":..}] (rounded places only; no addresses)
  std::function<bool()> trainer_running;   // is the outer-step trainer running (shown in /h/stats; the node that supervises this process reads it)
  std::function<void(const std::string&)> log = [](const std::string&) {};
};

template <class H> class WebDoor {
 public:
  WebDoor(H& h, WebDoorOpts o) : h_(h), o_(std::move(o)) {}
  int active_helpers() { std::lock_guard<std::mutex> lk(mu_); const double t = now_s(); int n = 0; for (auto& kv : seen_) if (t - kv.second < o_.active_s) n++; return n; }
  double last_activity() { std::lock_guard<std::mutex> lk(mu_); double m = 0; for (auto& kv : seen_) m = std::max(m, kv.second); return m; }
  static double clock_s() { return now_s(); }
  void run(int listen_fd, std::atomic<bool>& stop) {
    while (!stop) {
      pollfd p{}; p.fd = listen_fd; p.events = POLLIN; if (sock::poll(&p, 1, 200) <= 0) continue; sockaddr_in pa{}; socklen_t pl = sizeof pa;
      const int fd = accept(listen_fd, (sockaddr*)&pa, &pl); if (fd < 0) continue; char ip[INET_ADDRSTRLEN] = ""; inet_ntop(AF_INET, &pa.sin_addr, ip, sizeof ip); const std::string peer = ip;
      { std::lock_guard<std::mutex> lk(mu_); if (conn_[peer] >= o_.max_conn_per_ip) { sock::close(fd); continue; } conn_[peer]++; }
      std::thread([this, fd, peer] { try { serve(fd, peer); } catch (std::exception&) {} sock::close(fd); std::lock_guard<std::mutex> lk(mu_); conn_[peer]--; }).detach();
    }
  }
 private:
  H& h_; WebDoorOpts o_; std::mutex mu_; std::map<std::string, int> conn_; std::map<std::string, double> last_push_, seen_, last_ask_; std::map<std::string, std::deque<double>> strikes_; std::map<std::string, std::pair<std::string, double>> text_cache_; std::string nodes_cache_ = "[]"; double nodes_at_ = -1e9; std::vector<double> norms_; std::deque<float> loss_;   // loss_: what the helpers say their training loss was, in the order their updates were accepted (display only)
  static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
  static std::string file(const std::string& p) { std::ifstream f(p, std::ios::binary); return std::string((std::istreambuf_iterator<char>(f)), {}); }
  static bool reply(int fd, int code, const std::string& body, const std::string& type = "text/plain; charset=utf-8", const std::string& extra = "") {
    const char* msg = code == 200 ? "OK" : code == 403 ? "Forbidden" : code == 404 ? "Not Found" : code == 413 ? "Payload Too Large" : code == 429 ? "Too Many Requests" : "Error";
    std::string h = "HTTP/1.1 " + std::to_string(code) + " " + msg + "\r\nContent-Type: " + type + "\r\nContent-Length: " + std::to_string(body.size()) + "\r\nCache-Control: no-store\r\nConnection: close\r\nAccess-Control-Expose-Headers: X-Line\r\n" + extra + "\r\n";
    return net::send_fd(fd, h.data(), h.size()) && net::send_fd(fd, body.data(), body.size());
  }
  static std::string clean(std::string s) { for (auto& c : s) if (c == '\r' || c == '\n') c = ' '; return s; }
  void serve(int fd, const std::string& peer) {
    net::set_timeout(fd, 15000); std::string buf; char tmp[8192]; size_t hend;
    while ((hend = buf.find("\r\n\r\n")) == std::string::npos) { if (buf.size() > 16384) return; ssize_t n = sock::recv(fd, tmp, sizeof tmp, 0); if (n <= 0) return; buf.append(tmp, (size_t)n); }
    const std::string head = buf.substr(0, hend); std::string body = buf.substr(hend + 4); const size_t sp1 = head.find(' '), sp2 = head.find(' ', sp1 + 1); if (sp1 == std::string::npos || sp2 == std::string::npos) return;
    const std::string method = head.substr(0, sp1); std::string path = head.substr(sp1 + 1, sp2 - sp1 - 1), query; if (auto q = path.find('?'); q != std::string::npos) { query = path.substr(q + 1); path.resize(q); }
    std::string lower = head; for (auto& c : lower) c = (char)tolower((unsigned char)c);
    auto header = [&](const std::string& k) { const size_t p = lower.find("\n" + k + ":"); if (p == std::string::npos) return std::string(); size_t b = p + k.size() + 2, e = head.find('\r', b); std::string v = head.substr(b, e == std::string::npos ? std::string::npos : e - b); while (!v.empty() && v[0] == ' ') v.erase(0, 1); return v; };
    size_t clen = 0; { const std::string c = header("content-length"); if (!c.empty()) clen = strtoul(c.c_str(), nullptr, 10); }
    if (clen > o_.max_body) return void(reply(fd, 413, "too large"));
    net::set_timeout(fd, 120000); while (body.size() < clen) { ssize_t n = sock::recv(fd, tmp, sizeof tmp, 0); if (n <= 0) return; body.append(tmp, (size_t)n); }
    // the page and the core need no code (the page asks the visitor's code from the link); everything that touches the model does
    if (method == "GET" && (path == "/" || path == "/helper")) { const std::string p = file(o_.dir + "/helper.html"); return void(p.empty() ? reply(fd, 404, "the page (web/helper.html) is not here: --web-dir DIR") : reply(fd, 200, p, "text/html; charset=utf-8")); }
    if (method == "GET" && path == "/helper.wasm") { const std::string w = file(o_.dir + "/helper.wasm"); return void(w.empty() ? reply(fd, 404, "web/helper.wasm is not here") : reply(fd, 200, w, "application/wasm")); }
    if (method == "GET" && path == "/h/stats") return void(reply(fd, 200, stats(), "application/json"));   // (public: numbers only, to show on the page)
    std::string code = header("x-code"); if (code.empty()) { const size_t p = query.find("code="); if (p != std::string::npos) { code = query.substr(p + 5); code = code.substr(0, code.find('&')); } }
    if (!o_.code.empty() && code != o_.code) return void(reply(fd, 403, "this helper page needs its code (open the link you were given)"));
    std::string out; std::string wid = header("x-id"); if (!net::valid_web_id(wid)) { wid.clear(); for (char c : peer) wid += c == '.' ? '-' : c; wid = "ip-" + wid; }   // (a browser tells its account ID; without one the address stands in)
    const std::string who = "web:" + wid;
    if (path == "/h/hello" || path == "/h/pull" || path == "/h/push") { std::lock_guard<std::mutex> lk(mu_); seen_[peer] = now_s(); if (seen_.size() > 5000) seen_.clear(); }
    if (path == "/h/account" && o_.leader_fn) { std::string r; try { r = o_.leader_fn("GET", "/account", "", wid); } catch (std::exception& e) { r = std::string("{\"error\":\"") + e.what() + "\"}"; } return void(reply(fd, 200, r, "application/json")); }
    if (path == "/h/ask" && method == "POST" && o_.leader_fn) {   // a question to the model, paid from this browser's account (the leader charges "web:ID")
      if (body.size() > 16384) return void(reply(fd, 413, "{\"error\":\"too long\"}", "application/json"));
      { std::lock_guard<std::mutex> lk(mu_); const double t = now_s(); auto it = last_ask_.find(peer); if (it != last_ask_.end() && t - it->second < 1.0) return void(reply(fd, 429, "{\"error\":\"one question at a time\"}", "application/json")); last_ask_[peer] = t; if (last_ask_.size() > 5000) last_ask_.clear(); }
      std::string r; try { r = o_.leader_fn("POST", "/v1/messages", body, wid); } catch (std::exception& e) { r = std::string("{\"error\":\"") + e.what() + "\"}"; } return void(reply(fd, 200, r, "application/json")); }
    if (path == "/h/hello") { const std::string r = h_.handle("ISLAND HELLO web-" + peer, "", who, out); return void(reply(fd, 200, out, "application/octet-stream", "X-Line: " + clean(r) + "\r\n")); }
    if (path == "/h/pull") { const std::string r = h_.handle("ISLAND PULL", "", who, out); return void(reply(fd, 200, out, "application/octet-stream", "X-Line: " + clean(r) + "\r\n")); }
    if (path == "/h/text") { std::string t = o_.text; const size_t pp = query.find("part="); std::string part = pp == std::string::npos ? "all" : query.substr(pp + 5, query.find('&', pp) == std::string::npos ? std::string::npos : query.find('&', pp) - pp - 5); if (!valid_part(h_.config(), part)) part = "all";
      if (t.empty() && o_.text_fn) { std::lock_guard<std::mutex> lk(mu_); auto& e = text_cache_[part]; if (e.first.empty() || now_s() - e.second > 600) { std::string g; try { g = o_.text_fn(part); } catch (std::exception&) {} if (!g.empty()) e = {g, now_s()}; } t = e.first; if (text_cache_.size() > 64) text_cache_.clear(); }
      if (t.empty()) return void(reply(fd, 404, "this coordinator has no training text for visitors (--web-data)")); size_t n = std::min(t.size(), o_.text_bytes), off = t.size() > n ? (size_t)(now_s() * 1000) % (t.size() - n + 1) : 0; return void(reply(fd, 200, t.substr(off, n))); }
    if (path == "/h/push" && method == "POST") {
      double push_dt = 60;
      { std::lock_guard<std::mutex> lk(mu_); const double t = now_s(); auto it = last_push_.find(peer); if (it != last_push_.end() && t - it->second < o_.min_push_gap_s) return void(reply(fd, 429, "ERR too fast: wait a moment")); push_dt = it == last_push_.end() ? 60.0 : t - it->second; last_push_[peer] = t; auto& sk = strikes_[peer]; while (!sk.empty() && t - sk.front() > 3600) sk.pop_front(); if (sk.size() >= 5) return void(reply(fd, 429, "ERR too many refused updates from this address: it earns nothing for an hour")); if (strikes_.size() > 5000) strikes_.clear(); if (last_push_.size() > 5000) last_push_.clear(); }
      const std::string base = header("x-base"), fmt = header("x-fmt"), tok = header("x-tokens"); std::string part = header("x-part"); if (part.empty()) part = "all"; if (!valid_part(h_.config(), part)) return void(reply(fd, 200, "ERR unknown part")); if (fmt != "q8" && fmt != "f32") return void(reply(fd, 200, "ERR format: q8 or f32"));
      double norm = 0; if (!plausible(body, fmt == "q8", norm, part)) { { std::lock_guard<std::mutex> lk(mu_); strikes_[peer].push_back(now_s()); } o_.log("an update from " + peer + " was refused: not a number, or far out of line with the others (size " + std::to_string(norm) + ")"); return void(reply(fd, 200, "ERR refused: the update looks wrong")); }
      const std::string r = h_.handle("ISLAND PUSH " + std::to_string(atol(base.c_str())) + " " + fmt + " " + std::to_string(std::max(0.0, std::min(atof(tok.c_str()), o_.max_tokens_per_s * std::min(push_dt, 300.0)))) + " 1 " + part, body, who, out);
      if (r.rfind("OK", 0) == 0) { std::lock_guard<std::mutex> lk(mu_); { const double l = atof(header("x-loss").c_str()); if (std::isfinite(l) && l > 0 && l < 100) { loss_.push_back((float)l); if (loss_.size() > 150) loss_.pop_front(); } } norms_.push_back(norm); if (norms_.size() > 40) norms_.erase(norms_.begin()); }
      return void(reply(fd, 200, clean(r)));
    }
    reply(fd, 404, "not found");
  }
  std::string with_helpers(const std::string& arr) {   // (mu_ is held by the caller: stats)
    std::string pts; { const double t = now_s(); std::set<std::string> seen; for (auto& kv : seen_) if (t - kv.second < o_.active_s) { geoip::Place p = geoip::shared().get(kv.first); if (!p.known) continue; char b[200]; snprintf(b, sizeof b, "{\"lat\":%.1f,\"lon\":%.1f,\"place\":\"%s\",\"browser\":true}", p.lat, p.lon, p.name.c_str()); if (seen.insert(b).second) pts += (pts.empty() ? "" : ",") + std::string(b); } }
    if (pts.empty()) return arr; if (arr.size() < 3 || arr.back() != ']') return "[" + pts + "]";
    return arr.substr(0, arr.size() - 1) + "," + pts + "]"; }
  int active_helpers_unlocked() { return active_helpers(); }
  // What the page shows before anybody starts: the size of the model, the work done so far, and how many helpers sent something lately (distinct addresses, last 5 minutes; no address leaves this process).
  std::string stats() {
    const Config& c = h_.config(); double params = 0; for (auto& sp : model_specs(c)) params += (double)spec_numel(sp); size_t active = 0; const double t = now_s();
    { std::lock_guard<std::mutex> lk(mu_); for (auto& kv : last_push_) if (t - kv.second < 300) active++; }
    char b[300]; snprintf(b, sizeof b, "{\"parameters\":%.0f,\"version\":%ld,\"arrivals\":%ld,\"tokens\":%.0f,\"helpers_now\":%zu,\"active\":%d,\"trainer\":%s,\"loss\":[", params, h_.version(), h_.arrivals(), h_.tokens(), active, active_helpers_unlocked(), o_.trainer_running && o_.trainer_running() ? "true" : "false"); std::string o = b;
    { std::lock_guard<std::mutex> lk(mu_); for (size_t i = 0; i < loss_.size(); i++) { char v[24]; snprintf(v, sizeof v, "%s%.3f", i ? "," : "", (double)loss_[i]); o += v; } } o += "],\"nodes\":"; { std::lock_guard<std::mutex> lk(mu_); if (o_.nodes_fn && now_s() - nodes_at_ > 30) { nodes_at_ = now_s(); try { nodes_cache_ = o_.nodes_fn(); } catch (std::exception&) {} } o += with_helpers(nodes_cache_); } return o + "}";
  }
  // The update must decode, hold only finite numbers, and not be o_.outlier_x times larger than the median of the recent accepted ones.
  bool plausible(const std::string& payload, bool q8, double& norm, const std::string& part) {
    Tensors d; if (!decode_delta(h_.config(), payload, q8, d, part)) return false; double s = 0; for (auto& kv : d) for (float x : kv.second) { if (!std::isfinite(x)) return false; s += (double)x * x; } norm = std::sqrt(s); if (norm < 1e-12) return false;
    std::lock_guard<std::mutex> lk(mu_); if (norms_.size() >= 5) { auto v = norms_; std::sort(v.begin(), v.end()); const double med = v[v.size() / 2]; if (med > 0 && norm > o_.outlier_x * med) return false; } return true;
  }
};

}  // namespace swarm::islands
