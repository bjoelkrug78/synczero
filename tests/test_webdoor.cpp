// The web door (src/webdoor.hpp) over real sockets with a stand-in for the browser: plain HTTP requests that do what web/helper.html does, with the same training core (IslandCore) the page runs as WebAssembly.
#include <atomic>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <thread>
#include "webdoor.hpp"
using namespace swarm;
static int fails = 0, checks = 0;
#define CHECK(c) do { checks++; if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
struct Resp { int code = 0; std::string line, body; };
static Resp http(int port, const std::string& method, const std::string& path, const std::string& body = "", const std::string& hdr = "") {
  Resp r; const int fd = net::dial("127.0.0.1", port, 3000); if (fd < 0) return r; net::set_timeout(fd, 20000);
  const std::string q = method + " " + path + " HTTP/1.1\r\nHost: x\r\nContent-Length: " + std::to_string(body.size()) + "\r\n" + hdr + "\r\n"; net::send_fd(fd, q.data(), q.size()); net::send_fd(fd, body.data(), body.size());
  std::string all; char b[8192]; ssize_t n; while ((n = sock::recv(fd, b, sizeof b, 0)) > 0) all.append(b, (size_t)n); sock::close(fd);
  const size_t he = all.find("\r\n\r\n"); if (he == std::string::npos) return r; r.code = atoi(all.c_str() + 9); r.body = all.substr(he + 4);
  const size_t xl = all.find("X-Line: "); if (xl != std::string::npos && xl < he) r.line = all.substr(xl + 8, all.find('\r', xl) - xl - 8); return r;
}
// `test_webdoor serve PORT SECONDS`: a coordinator with a small model and the door on PORT, for a real browser (tests/webdoor_firefox.sh)
static int serve(int port, int secs, bool experts) {
  Config c; c.d = 32; c.layers = 2; c.heads = 2; c.ctx = 24; c.ff = 64; if (experts) { c.experts = 4; c.topk = 2; } std::map<std::string, std::vector<float>> w; for (auto& s : model_specs(c)) { w[s.name].assign(spec_numel(s), 0.f); init_tensor(c, s.name, w[s.name].data(), w[s.name].size(), 5, 0.08f); }
  islands::Coordinator co(c, [&](const std::string& n) { return w.at(n).data(); }, 2, 1.0f, 0.0f, 0.5f); co.allow_web = true; if (experts) co.plan = islands::WorkPlan(c, "experts"); co.log = [](const std::string& m) { printf("[islands] %s\n", m.c_str()); fflush(stdout); };
  std::string text; for (const char* f : {"src/model.hpp", "src/master.hpp", "src/net.hpp"}) { std::ifstream in(f); text.append(std::istreambuf_iterator<char>(in), {}); }
  islands::WebDoorOpts o; o.dir = "web"; o.text = text; o.min_push_gap_s = 0.5; o.log = co.log; const int ls = net::listen_on("127.0.0.1", port); std::atomic<bool> stop{false}; islands::WebDoor<islands::Coordinator> door(co, o);
  std::thread t([&] { door.run(ls, stop); }); std::this_thread::sleep_for(std::chrono::seconds(secs)); stop = true; t.join(); printf("arrivals %ld version %ld\n", co.arrivals(), co.version()); return 0;
}
int main(int argc, char** argv) {
  if (argc > 3 && std::string(argv[1]) == "serve") return serve(atoi(argv[2]), atoi(argv[3]), argc > 4 && std::string(argv[4]) == "experts");
  Config c; c.d = 32; c.layers = 2; c.heads = 2; c.ctx = 24; c.ff = 64; std::map<std::string, std::vector<float>> w; for (auto& s : model_specs(c)) { w[s.name].assign(spec_numel(s), 0.f); init_tensor(c, s.name, w[s.name].data(), w[s.name].size(), 5, 0.08f); }
  islands::Coordinator co(c, [&](const std::string& n) { return w.at(n).data(); }, 4, 1.0f, 0.0f, 0.5f); co.allow_web = true;   // (nobody else is allowed: the door's visitors are)
  std::string text; for (const char* f : {"src/model.hpp", "src/master.hpp", "src/net.hpp"}) { std::ifstream in(f); text.append(std::istreambuf_iterator<char>(in), {}); }
  std::filesystem::create_directories("/tmp/webdoor_test"); std::ofstream("/tmp/webdoor_test/helper.html") << "<html>page</html>";
  islands::WebDoorOpts o; o.dir = "/tmp/webdoor_test"; o.text = text; o.code = "sesame"; o.min_push_gap_s = 0.0;
  const int ls = net::listen_on("127.0.0.1", 0); const int port = net::bound_port(ls); std::atomic<bool> stop{false}; islands::WebDoor<islands::Coordinator> door(co, o); std::thread srv([&] { door.run(ls, stop); });
  CHECK(http(port, "GET", "/helper").code == 200); CHECK(http(port, "GET", "/helper").body == "<html>page</html>"); CHECK(http(port, "GET", "/helper.wasm").code == 404);   // (no wasm in the test directory)
  CHECK(http(port, "POST", "/h/hello").code == 403); CHECK(http(port, "POST", "/h/pull?code=wrong").code == 403);   // the code is needed for the model
  const Resp h = http(port, "POST", "/h/hello?code=sesame"); CHECK(h.code == 200); CHECK(h.line.rfind("OK 256 32 2 2 24 64 0", 0) == 0);
  { const Resp st = http(port, "GET", "/h/stats"); CHECK(st.code == 200 && st.body.find("helpers_now") != std::string::npos && st.body.find("\"nodes\":[") != std::string::npos); }   // (the stats page answers: it once deadlocked on its own lock)
  const Resp t = http(port, "GET", "/h/text?code=sesame"); CHECK(t.code == 200 && t.body.size() == std::min(text.size(), o.text_bytes));
  islands::IslandCore core; std::string err; CHECK(core.init("256 32 2 2 24 64", "", t.body, "web-test", err));
  double first = 0; bool ok = true;
  for (int round = 0; round < 3; round++) {
    const Resp p = http(port, "POST", "/h/pull", "", "X-Code: sesame\r\n"); CHECK(p.code == 200 && p.line.rfind("OK ", 0) == 0); const long ver = atol(p.line.c_str() + 3); ok &= core.set_weights(p.body);
    const float loss = core.train(5, 4, 3e-3f); if (round == 0) first = loss; const std::string d = core.delta(false);
    const Resp r = http(port, "POST", "/h/push?code=sesame", d, "X-Base: " + std::to_string(ver) + "\r\nX-Fmt: f32\r\nX-Tokens: 480\r\n"); CHECK(r.body.rfind("OK ", 0) == 0);
  }
  CHECK(ok); CHECK(co.version() == 3 && co.arrivals() == 3); (void)first;
  CHECK(http(port, "POST", "/h/push?code=sesame", "junk", "X-Base: 0\r\nX-Fmt: f32\r\nX-Tokens: 1\r\n").body.rfind("ERR", 0) == 0);   // not an update
  // an update far larger than the others (a poisoned one): after enough normal ones it is refused and the model does not move
  for (int i = 0; i < 3; i++) { const Resp p = http(port, "POST", "/h/pull?code=sesame"); core.set_weights(p.body); core.train(5, 4, 3e-3f); http(port, "POST", "/h/push?code=sesame", core.delta(false), "X-Base: " + std::to_string(atol(p.line.c_str() + 3)) + "\r\nX-Fmt: f32\r\nX-Tokens: 480\r\n"); }
  { const Resp p = http(port, "POST", "/h/pull?code=sesame"); islands::Tensors big; CHECK(islands::decode_delta(c, core.delta(false), false, big)); for (auto& kv : big) for (auto& x : kv.second) x *= 1000.f;
    std::string pl; { std::map<std::string, std::vector<float>> z = big; pl = islands::pack_weights(c, [&](const std::string& n) { return (const float*)z.at(n).data(); }); }
    const long before = co.version(); const Resp r = http(port, "POST", "/h/push?code=sesame", pl, "X-Base: " + std::to_string(atol(p.line.c_str() + 3)) + "\r\nX-Fmt: f32\r\nX-Tokens: 480\r\n"); CHECK(r.body.rfind("ERR refused", 0) == 0); CHECK(co.version() == before); }
  // rate limit: two pushes within the gap from one address
  { islands::WebDoorOpts o2 = o; o2.min_push_gap_s = 30; const int l2 = net::listen_on("127.0.0.1", 0); const int p2 = net::bound_port(l2); std::atomic<bool> st2{false}; islands::WebDoor<islands::Coordinator> d2(co, o2); std::thread s2([&] { d2.run(l2, st2); });
    const std::string d = core.delta(false); const Resp a = http(p2, "POST", "/h/push?code=sesame", d, "X-Base: 0\r\nX-Fmt: f32\r\nX-Tokens: 1\r\n"); const Resp b = http(p2, "POST", "/h/push?code=sesame", d, "X-Base: 0\r\nX-Fmt: f32\r\nX-Tokens: 1\r\n"); (void)a; CHECK(b.code == 429);
    st2 = true; s2.join(); sock::close(l2); }
  // junk protection: an update that changes nothing is refused (it earns nothing), and five refused updates in an hour shut that address out for the hour
  { islands::WebDoorOpts o3 = o; o3.min_push_gap_s = 0; const int l3 = net::listen_on("127.0.0.1", 0); const int p3 = net::bound_port(l3); std::atomic<bool> st3{false}; islands::WebDoor<islands::Coordinator> d3(co, o3); std::thread s3([&] { d3.run(l3, st3); });
    islands::Tensors z; CHECK(islands::decode_delta(c, core.delta(false), false, z)); for (auto& kv : z) for (auto& x : kv.second) x = 0.f;
    std::string zp = islands::pack_weights(c, [&](const std::string& n) { return (const float*)z.at(n).data(); }); const long before = co.version();
    for (int i = 0; i < 5; i++) { const Resp r = http(p3, "POST", "/h/push?code=sesame", zp, "X-Base: 0\r\nX-Fmt: f32\r\nX-Tokens: 480\r\n"); CHECK(r.body.rfind("ERR refused", 0) == 0); }
    CHECK(http(p3, "POST", "/h/push?code=sesame", core.delta(false), "X-Base: 0\r\nX-Fmt: f32\r\nX-Tokens: 480\r\n").code == 429); CHECK(co.version() == before);
    st3 = true; s3.join(); sock::close(l3); }
  { const Resp r = http(port, "POST", "/h/push?code=sesame", core.delta(true), "X-Base: 0\r\nX-Fmt: q8\r\nX-Tokens: 1\r\n"); CHECK(r.body.rfind("ERR format: float32 only", 0) == 0); }   // int8 updates are refused: int8 is for inference only
  // the text a visitor trains on depends on the part it was given: the door asks text_fn for the part (cached), an unknown part gets "all"
  { Config m = c; m.experts = 4; m.topk = 2; std::map<std::string, std::vector<float>> w2; for (auto& sp : model_specs(m)) w2[sp.name].assign(spec_numel(sp), 0.f);
    islands::Coordinator co2(m, [&](const std::string& n) { return w2.at(n).data(); }, 2, 1.0f, 0.0f, 0.5f); co2.allow_web = true; islands::WebDoorOpts o2; o2.dir = "/tmp/webdoor_test"; int calls = 0; std::string last;
    o2.text_fn = [&](const std::string& part) { calls++; last = part; return "text for " + part + std::string(200, 'x'); };
    const int l3 = net::listen_on("127.0.0.1", 0); const int p3 = net::bound_port(l3); std::atomic<bool> st3{false}; islands::WebDoor<islands::Coordinator> d3(co2, o2); std::thread s3([&] { d3.run(l3, st3); });
    CHECK(http(p3, "GET", "/h/text?part=e2").body.rfind("text for e2", 0) == 0 && last == "e2"); CHECK(http(p3, "GET", "/h/text?part=e2").body.rfind("text for e2", 0) == 0 && calls == 1);   // (cached)
    CHECK(http(p3, "GET", "/h/text?part=e9").body.rfind("text for all", 0) == 0); CHECK(http(p3, "GET", "/h/text").body.rfind("text for all", 0) == 0);
    st3 = true; s3.join(); sock::close(l3); }
  stop = true; srv.join(); sock::close(ls); printf("%d checks, %d failed\n", checks, fails); return fails ? 1 : 0;
}
