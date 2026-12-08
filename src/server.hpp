// HTTP front-end. Speaks the Anthropic Messages API (what Claude Code uses via
// ANTHROPIC_BASE_URL) and the OpenAI chat-completions API, plus /status for oversight.
// Binds to 127.0.0.1 by default; there is no authentication.
#pragma once
#include <unistd.h>
#include <atomic>
#include <chrono>
#include <map>
#include <mutex>
#include <thread>
#include "backend.hpp"
#include "sock.hpp"
#include "net.hpp"
#include "cluster.hpp"

namespace swarm {

// Length of the valid UTF-8 sequence starting at s[i] (strict: no overlong forms, no surrogates,
// nothing above U+10FFFF), or 0 if s[i] does not start one.
inline size_t utf8_seq_len(const std::string& s, size_t i) {
  unsigned char c = s[i]; if (c < 0x80) return 1;
  size_t n = (c >= 0xC2 && c <= 0xDF) ? 2 : (c >= 0xE0 && c <= 0xEF) ? 3 : (c >= 0xF0 && c <= 0xF4) ? 4 : 0;
  if (!n || i + n > s.size()) return 0;
  unsigned char lo = 0x80, hi = 0xBF, c1 = s[i + 1];
  if (c == 0xE0) lo = 0xA0; else if (c == 0xED) hi = 0x9F; else if (c == 0xF0) lo = 0x90; else if (c == 0xF4) hi = 0x8F;
  if (c1 < lo || c1 > hi) return 0;
  for (size_t k = 2; k < n; k++) if (((unsigned char)s[i + k] & 0xC0) != 0x80) return 0;
  return n;
}
// Replace every byte that is not part of a valid UTF-8 sequence by '?' (JSON must be valid UTF-8).
inline std::string sanitize_utf8(const std::string& s) {
  std::string r;
  for (size_t i = 0; i < s.size();) { size_t n = utf8_seq_len(s, i); if (n) { r.append(s, i, n); i += n; } else { r += '?'; i++; } }
  return r;
}
// largest end <= to that does not cut a multi-byte sequence
inline size_t utf8_safe_end(const std::string& s, size_t from, size_t to) {
  for (size_t k = 1; k <= 3 && to >= from + k; k++) {
    unsigned char c = s[to - k];
    if ((c & 0xC0) == 0x80) continue;
    size_t n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
    return n > k ? to - k : to;
  }
  return to;
}

class LocalBackend : public Backend {  // whole model in this process (weights from a local cluster dir)
 public:
  LocalBackend(Model& m, Cluster& cl, const bpe::Tokenizer* tk = nullptr) : m_(m), cl_(cl), tk_(tk) {}
  const bpe::Tokenizer* tokenizer() override { return tk_; }
  void generate(std::vector<int> toks, int max_new, float temp, int top_k, std::mt19937_64& rng, const std::function<bool(int)>& emit) override {
    std::lock_guard<std::mutex> lk(mu_); m_.generate(std::move(toks), max_new, temp, top_k, rng, emit);
  }
  Json status() override { return cl_.status(); }
  std::string describe() override { char b[160]; snprintf(b, sizeof b, "(local, %zu params, %zu node dirs)", count_params(m_.c), cl_.nodes.size()); return b; }
 private:
  Model& m_; Cluster& cl_; const bpe::Tokenizer* tk_; std::mutex mu_;
};

class Server {
 public:
  Server(Backend& be, std::string name) : be_(be), name_(std::move(name)) {}
  int port() const { return port_.load(); }   // the port really bound (0 until the server is listening)

  void run(const std::string& host, int port) {
    int s = socket(AF_INET, SOCK_STREAM, 0); int one = 1;
    sock::reuse_addr(s);
    sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(port); inet_pton(AF_INET, host.c_str(), &a.sin_addr);
    if (bind(s, (sockaddr*)&a, sizeof a) < 0 && port != 0) { fprintf(stderr, "API port %d is taken, using a free one\n", port); a.sin_port = 0; }
    if (a.sin_port == 0 ? bind(s, (sockaddr*)&a, sizeof a) < 0 : false) { perror("bind"); exit(1); }
    if (listen(s, 16) < 0) { perror("listen"); exit(1); }
    { socklen_t l = sizeof a; getsockname(s, (sockaddr*)&a, &l); port = ntohs(a.sin_port); port_ = port; }
    printf("synczero API on http://%s:%d  model '%s'  %s\n", host.c_str(), port, name_.c_str(), be_.describe().c_str());
    fflush(stdout);
    for (;;) {
      sockaddr_in pa{}; socklen_t pl = sizeof pa; int c = accept(s, (sockaddr*)&pa, &pl); if (c < 0) continue; net::nodelay(c);
      char ipb[INET_ADDRSTRLEN] = ""; inet_ntop(AF_INET, &pa.sin_addr, ipb, sizeof ipb); const std::string ip = ipb;
      // Rate limits that do not need a budget: a flood of connections must not exhaust the leader's threads and memory. A whole server at most kMaxConns, one address at most
      // kPerIp (this machine more: it is the operator's own tools). The excess is told to come back in a second.
      const bool local = ip.rfind("127.", 0) == 0; bool admit = conns_.load() < kMaxConns;
      if (admit) { std::lock_guard<std::mutex> lk(ipmu_); int& n = per_ip_[ip]; if (n >= (local ? 4 * kPerIp : kPerIp)) admit = false; else n++; }
      if (!admit) { send_all(c, "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"); sock::close(c); continue; }
      conns_++;
      std::thread([this, c, ip] { try { handle(c); } catch (std::exception& e) { fprintf(stderr, "req error: %s\n", e.what()); } sock::close(c); conns_--; { std::lock_guard<std::mutex> lk(ipmu_); if (--per_ip_[ip] <= 0) per_ip_.erase(ip); } }).detach();
    }
  }

 private:
  static constexpr int kMaxConns = 512, kPerIp = 64; static constexpr size_t kMaxBody = 4u << 20;   // connections at once; per address; the largest request body
  Backend& be_; std::string name_; std::atomic<unsigned> counter_{0}; std::atomic<int> port_{0}, conns_{0}; std::mutex ipmu_; std::map<std::string, int> per_ip_;

  static void send_all(int fd, const std::string& s) {
    for (size_t o = 0; o < s.size();) { ssize_t n = sock::send(fd, s.data() + o, s.size() - o, sock::kNoSignal); if (n <= 0) throw std::runtime_error("client gone"); o += n; }
  }
  static void respond(int fd, int code, const std::string& body, const char* ctype = "application/json", const std::string& extra = "") {
    const char* msg = code == 200 ? "OK" : code == 401 ? "Unauthorized" : code == 402 ? "Payment Required" : code == 403 ? "Forbidden" : code == 404 ? "Not Found" : code == 413 ? "Payload Too Large" : code == 429 ? "Too Many Requests" : code == 500 ? "Internal Server Error" : code == 503 ? "Service Unavailable" : "Bad Request";
    send_all(fd, "HTTP/1.1 " + std::to_string(code) + " " + msg + "\r\nContent-Type: " + ctype + "\r\n" + extra +
                     "Content-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body);
  }
  // A refused request: 401 (a credential that does not check out) or 429 (the budget is used up and the swarm is busy) in the shape the Anthropic and OpenAI clients expect.
  static void refuse(int fd, const Admission& a) {
    Json e = Json::object(); e.set("type", "error").set("error", Json::object().set("type", a.code == 402 ? "insufficient_tokens" : a.code == 429 ? "rate_limit_error" : a.code == 401 ? "authentication_error" : a.code == 403 ? "permission_error" : "api_error").set("message", a.message));
    respond(fd, a.code, e.dump(), "application/json", a.headers + (a.retry_after > 0 ? "Retry-After: " + std::to_string(a.retry_after) + "\r\n" : std::string()));
  }
  struct Ticket { Backend& be; Admission ad; int prompt; int used = 0; ~Ticket() { be.settle(ad, prompt, used); } };   // charges what the request really used, whatever way it ends
  static void error(int fd, int code, const std::string& m) {
    Json e = Json::object(); e.set("type", "error").set("error", Json::object().set("type", "invalid_request_error").set("message", m));
    respond(fd, code, e.dump());
  }

  static std::string text_of(const Json& c) {
    if (c.t == Json::Str) return c.s;
    std::string r;
    for (auto& b : c.a) {
      std::string ty = b.get("type").str();
      if (ty == "text") r += b.get("text").str();
      else if (ty == "tool_result") r += text_of(b.get("content"));
    }
    return r;
  }
  static std::string build_prompt(const Json& req) {
    std::string out;
    if (!req.get("system").is_null()) out += "System: " + text_of(req.get("system")) + "\n";
    for (auto& m : req.get("messages").a) {
      std::string role = m.get("role").str();
      out += (role == "assistant" ? "Assistant: " : role == "system" ? "System: " : "User: ") + text_of(m.get("content")) + "\n";
    }
    return out + "Assistant:";
  }

  struct Gen { int max_tokens = 128; float temp = 0.8f; int top_k = 40; std::vector<std::string> stops{"\nUser:"}; };
  static Gen gen_params(const Json& r) {
    Gen g; g.max_tokens = (int)r.get("max_tokens").num(128); if (g.max_tokens > 4096) g.max_tokens = 4096;
    g.temp = (float)r.get("temperature").num(0.8);
    for (auto& s : r.get("stop_sequences").a) g.stops.push_back(s.str());
    if (r.get("stop").t == Json::Str) g.stops.push_back(r.get("stop").s);
    for (auto& s : r.get("stop").a) g.stops.push_back(s.str());
    return g;
  }

  // Runs generation; streams safe text through emit(). Returns {output_tokens, hit_stop}.
  int count_tokens(const std::string& prompt) { const bpe::Tokenizer* tk = be_.tokenizer(); return tk ? (int)tk->encode(prompt).size() : (int)prompt.size(); }
  std::pair<int, bool> generate(const std::string& prompt, const Gen& g, const std::function<void(const std::string&)>& emit) {
    const bpe::Tokenizer* tk = be_.tokenizer();   // a model with a tokenizer is given token ids and gives them back; a byte-level model, bytes
    std::vector<int> toks; if (tk) toks = tk->encode(prompt); else for (unsigned char ch : prompt) toks.push_back(ch);
    g_served = Served{};
    std::mt19937_64 rng(std::chrono::steady_clock::now().time_since_epoch().count());
    size_t hold = 0; for (auto& s : g.stops) hold = std::max(hold, s.size());
    std::string out; size_t emitted = 0; int n = 0; bool stopped = false;
    be_.generate(toks, g.max_tokens, g.temp, g.top_k, rng, [&](int b) {
      if (tk && b == tk->end_of_text()) { n++; stopped = true; return false; }   // the end of a document: the story is over
      const size_t before = out.size(); if (tk) out += tk->token_bytes(b); else out += (char)b; n++;
      for (auto& s : g.stops) if (!s.empty() && out.size() >= s.size()) { const size_t from = before >= s.size() - 1 ? before - (s.size() - 1) : 0; const size_t p = out.find(s, from); if (p != std::string::npos) { out.resize(p); stopped = true; return false; } }   // (a token can hold the end of a stop sequence in the middle)
      if (out.size() > hold) {
        size_t end = utf8_safe_end(out, emitted, out.size() - hold);
        if (end > emitted) { emit(sanitize_utf8(out.substr(emitted, end - emitted))); emitted = end; }
      }
      return true;
    });
    if (out.size() > emitted) emit(sanitize_utf8(out.substr(emitted)));
    return {n, stopped};
  }

  void handle(int fd) {
    bool streaming = false;
    try { handle_inner(fd, streaming); }
    catch (std::exception& e) {
      fprintf(stderr, "request error: %s\n", e.what());
      Json err = Json::object(); err.set("type", "error").set("error", Json::object().set("type", "api_error").set("message", std::string(e.what())));
      int code = dynamic_cast<ServiceUnavailable*>(&e) ? 503 : 500;
      try { if (streaming) send_all(fd, "event: error\ndata: " + err.dump() + "\n\n"); else respond(fd, code, err.dump()); } catch (...) {}
    }
  }
  void handle_inner(int fd, bool& streaming) {
    net::set_timeout(fd, 15000);   // a client that dribbles its request in too slowly is cut off (slowloris); the generation itself may take long
    std::string buf; char tmp[8192]; size_t hend;
    while ((hend = buf.find("\r\n\r\n")) == std::string::npos) { ssize_t n = sock::recv(fd, tmp, sizeof tmp, 0); if (n <= 0) { static std::atomic<int> logged{0}; if (logged++ < 20) fprintf(stderr, "[http] a connection ended before a request came (recv returned %ld, socket error %d, %zu bytes so far)\n", (long)n, sock::last_error(), buf.size()); return; } buf.append(tmp, n); if (buf.size() > (1 << 20)) return; }
    std::string head = buf.substr(0, hend), body = buf.substr(hend + 4);
    size_t sp1 = head.find(' '), sp2 = head.find(' ', sp1 + 1);
    std::string method = head.substr(0, sp1), path = head.substr(sp1 + 1, sp2 - sp1 - 1);
    if (auto q = path.find('?'); q != std::string::npos) path.resize(q);
    size_t clen = 0; std::string lower = head; for (auto& ch : lower) ch = tolower(ch);
    if (auto p = lower.find("content-length:"); p != std::string::npos) clen = strtoul(lower.c_str() + p + 15, nullptr, 10);
    const size_t limit = path == "/admin/update" ? (64u << 20) : kMaxBody;   // (a release package: owner-signed, checked after it is read)
    if (clen > limit) return error(fd, 413, "the request body is larger than " + std::to_string(limit >> 20) + " MB");
    while (body.size() < clen) { ssize_t n = sock::recv(fd, tmp, sizeof tmp, 0); if (n <= 0) return; body.append(tmp, n); }
    net::set_timeout(fd, 900000);

    Headers hdr;   // names lower-cased, values as sent; ":peer" is where the connection came from
    { size_t pos = head.find('\n'); while (pos != std::string::npos) { const size_t e = head.find('\n', pos + 1); std::string ln = head.substr(pos + 1, (e == std::string::npos ? head.size() : e) - pos - 1);
        while (!ln.empty() && (ln.back() == '\r' || ln.back() == ' ')) ln.pop_back(); const size_t c = ln.find(':');
        if (c != std::string::npos) { std::string k = ln.substr(0, c), v = ln.substr(c + 1); for (auto& ch : k) ch = (char)tolower((unsigned char)ch); while (!v.empty() && v[0] == ' ') v.erase(0, 1); hdr[k] = v; }
        pos = e; }
      sockaddr_in pa{}; socklen_t pl = sizeof pa; char ip[INET_ADDRSTRLEN] = ""; if (getpeername(fd, (sockaddr*)&pa, &pl) == 0) inet_ntop(AF_INET, &pa.sin_addr, ip, sizeof ip); hdr[":peer"] = ip; hdr[":peerport"] = std::to_string(ntohs(pa.sin_port));
      sockaddr_in la{}; socklen_t ll = sizeof la; char lip[INET_ADDRSTRLEN] = ""; if (getsockname(fd, (sockaddr*)&la, &ll) == 0) inet_ntop(AF_INET, &la.sin_addr, lip, sizeof lip); hdr[":local"] = lip; }   // (":local": the address the client connected TO)
    if (!net::api_public_ok(hdr[":peer"], method, path, hdr)) return respond(fd, 403, "{\"error\":\"from outside this network only what other nodes need is served here (status, releases, the tokenizer, signed admin calls): the dashboard and the chat API are for this machine and your local network (SYNCZERO_API_PUBLIC=open opens them)\"}");
    { std::string out; int code = 200; if (be_.admin(method, path, body, hdr, out, code)) return respond(fd, code, out); }
    if (method == "GET" && path == "/metrics") { std::string h = be_.metrics(); if (!h.empty()) return respond(fd, 200, h, "text/plain; version=0.0.4; charset=utf-8"); }
    if (method == "GET" && (path == "/ui" || path == "/")) { std::string h = be_.ui(); if (!h.empty()) return respond(fd, 200, h, "text/html; charset=utf-8"); }
    if (method == "GET" && path == "/status/full") return respond(fd, 200, be_.status_full().dump());
    if (method == "GET" && (path == "/status" || path == "/health")) return respond(fd, 200, be_.status().dump());
    if (method == "GET" && path == "/v1/models") {
      Json d = Json::array(); d.push(Json::object().set("id", name_).set("type", "model").set("object", "model").set("display_name", name_));
      return respond(fd, 200, Json::object().set("data", d).set("object", "list").dump());
    }
    if (method != "POST") return error(fd, 404, "not found: " + path);
    Json req; try { req = Json::parse(body); } catch (std::exception& e) { return error(fd, 400, e.what()); }
    bool stream = req.get("stream").b;
    std::string id = "msg_sw" + std::to_string(++counter_);

    if (path == "/v1/messages/count_tokens")
      return respond(fd, 200, Json::object().set("input_tokens", build_prompt(req).size()).dump());

    if (path == "/v1/messages") {  // Anthropic Messages API
      std::string prompt = build_prompt(req); Gen g = gen_params(req);
      Admission ad = be_.admit(hdr, count_tokens(prompt), g.max_tokens); if (!ad.ok) return refuse(fd, ad); Ticket tk{be_, ad, count_tokens(prompt)};
      if (!stream) {
        std::string text; auto [n, stopped] = generate(prompt, g, [&](const std::string& s) { text += s; }); tk.used = n;
        Json c = Json::array(); c.push(Json::object().set("type", "text").set("text", text));
        Json r = Json::object();
        r.set("id", id).set("type", "message").set("role", "assistant").set("model", name_).set("content", c)
            .set("stop_reason", stopped ? "end_turn" : "max_tokens").set("stop_sequence", Json())
            .set("usage", Json::object().set("input_tokens", prompt.size()).set("output_tokens", n));
        if (g_served.version >= 0) r.set("swarm", Json::object().set("version", g_served.version).set("moved", g_served.moved));   // which version of the model answered
        return respond(fd, 200, r.dump(), "application/json", ad.headers);
      }
      streaming = true;
      send_all(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n" + ad.headers + "Connection: close\r\n\r\n");
      auto sse = [&](const char* ev, const Json& j) { send_all(fd, std::string("event: ") + ev + "\ndata: " + j.dump() + "\n\n"); };
      Json msg = Json::object();
      msg.set("id", id).set("type", "message").set("role", "assistant").set("model", name_).set("content", Json::array())
          .set("stop_reason", Json()).set("stop_sequence", Json())
          .set("usage", Json::object().set("input_tokens", prompt.size()).set("output_tokens", 0));
      sse("message_start", Json::object().set("type", "message_start").set("message", msg));
      sse("content_block_start", Json::object().set("type", "content_block_start").set("index", 0).set("content_block", Json::object().set("type", "text").set("text", "")));
      auto [n, stopped] = generate(prompt, g, [&](const std::string& s) {
        sse("content_block_delta", Json::object().set("type", "content_block_delta").set("index", 0).set("delta", Json::object().set("type", "text_delta").set("text", s)));
      });
      tk.used = n; sse("content_block_stop", Json::object().set("type", "content_block_stop").set("index", 0));
      sse("message_delta", Json::object().set("type", "message_delta")
          .set("delta", Json::object().set("stop_reason", stopped ? "end_turn" : "max_tokens").set("stop_sequence", Json()))
          .set("usage", Json::object().set("output_tokens", n)));
      sse("message_stop", Json::object().set("type", "message_stop"));
      return;
    }

    if (path == "/v1/chat/completions") {  // OpenAI-compatible
      std::string prompt = build_prompt(req); Gen g = gen_params(req);
      Admission ad = be_.admit(hdr, count_tokens(prompt), g.max_tokens); if (!ad.ok) return refuse(fd, ad); Ticket tk{be_, ad, count_tokens(prompt)};
      long now = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
      auto chunk = [&](const Json& delta, const Json& fin) {
        Json ch = Json::array(); ch.push(Json::object().set("index", 0).set("delta", delta).set("finish_reason", fin));
        return Json::object().set("id", id).set("object", "chat.completion.chunk").set("created", now).set("model", name_).set("choices", ch);
      };
      if (!stream) {
        std::string text; auto [n, stopped] = generate(prompt, g, [&](const std::string& s) { text += s; }); tk.used = n;
        Json ch = Json::array();
        ch.push(Json::object().set("index", 0).set("message", Json::object().set("role", "assistant").set("content", text)).set("finish_reason", stopped ? "stop" : "length"));
        return respond(fd, 200, Json::object().set("id", id).set("object", "chat.completion").set("created", now).set("model", name_).set("choices", ch)
            .set("usage", Json::object().set("prompt_tokens", prompt.size()).set("completion_tokens", n).set("total_tokens", prompt.size() + n)).dump(), "application/json", ad.headers);
      }
      streaming = true;
      send_all(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n" + ad.headers + "Connection: close\r\n\r\n");
      auto data = [&](const std::string& s) { send_all(fd, "data: " + s + "\n\n"); };
      data(chunk(Json::object().set("role", "assistant").set("content", ""), Json()).dump());
      auto [n, stopped] = generate(prompt, g, [&](const std::string& s) { data(chunk(Json::object().set("content", s), Json()).dump()); }); tk.used = n;
      data(chunk(Json::object(), stopped ? "stop" : "length").dump()); data("[DONE]");
      return;
    }
    if (path == "/v1/completions") {   // OpenAI-style raw completion: the prompt is continued exactly as given (this is what a BASE model is for; /v1/messages wraps the text as "User: ... Assistant:")
      const std::string prompt = req.get("prompt").str(); Gen g = gen_params(req); g.stops.erase(g.stops.begin());   // no chat framing: only the stops the client asked for
      Admission ad = be_.admit(hdr, count_tokens(prompt), g.max_tokens); if (!ad.ok) return refuse(fd, ad); Ticket tk{be_, ad, count_tokens(prompt)};
      long now = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
      auto chunk = [&](const std::string& text, const Json& fin) {
        Json ch = Json::array(); ch.push(Json::object().set("text", text).set("index", 0).set("finish_reason", fin));
        return Json::object().set("id", id).set("object", "text_completion").set("created", now).set("model", name_).set("choices", ch);
      };
      if (!stream) {
        std::string text; auto [n, stopped] = generate(prompt, g, [&](const std::string& s) { text += s; }); tk.used = n;
        Json r = chunk(text, stopped ? "stop" : "length");
        r.set("usage", Json::object().set("prompt_tokens", prompt.size()).set("completion_tokens", n).set("total_tokens", prompt.size() + n));
        if (g_served.version >= 0) r.set("swarm", Json::object().set("version", g_served.version).set("moved", g_served.moved));
        return respond(fd, 200, r.dump(), "application/json", ad.headers);
      }
      streaming = true;
      send_all(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n" + ad.headers + "Connection: close\r\n\r\n");
      auto data = [&](const std::string& s) { send_all(fd, "data: " + s + "\n\n"); };
      auto [n, stopped] = generate(prompt, g, [&](const std::string& s) { data(chunk(s, Json()).dump()); }); tk.used = n;
      data(chunk("", stopped ? "stop" : "length").dump()); data("[DONE]");
      return;
    }
    error(fd, 404, "not found: " + path);
  }
};

}  // namespace swarm
