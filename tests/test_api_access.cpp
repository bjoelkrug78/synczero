// Who may use the HTTP API (src/net.hpp, api_public_ok): this machine and private addresses everything; the internet only what other nodes and the owner's signed tools need.
#include <cstdio>
#include "net.hpp"
using namespace swarm;
static int fails = 0, checks = 0;
#define CHECK(c) do { checks++; if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
int main() {
  unsetenv("SYNCZERO_API_PUBLIC");
  for (const char* ip : {"127.0.0.1", "10.1.2.3", "172.16.0.9", "172.31.255.1", "192.168.1.50", "169.254.3.4", "::1", ""}) CHECK(net::private_address(ip));
  for (const char* ip : {"8.8.8.8", "172.32.0.1", "172.15.0.1", "100.64.0.1", "192.169.0.1", "203.0.113.7"}) CHECK(!net::private_address(ip));
  for (const char* ip : {"127.0.0.1", "192.168.0.7"}) for (const char* p : {"/ui", "/", "/v1/messages", "/metrics", "/status/full", "/status"}) CHECK(net::api_public_ok(ip, "GET", p));
  const std::string pub = "203.0.113.7";
  for (const char* p : {"/status", "/health", "/update", "/tokenizer", "/data/manifest", "/status?x=1", "/ui", "/"}) CHECK(net::api_public_ok(pub, "GET", p));   // (the dashboard page only reads /status)
  for (const char* p : {"/data/holders", "/admin/update", "/admin/serve", "/admin/data/commit"}) CHECK(net::api_public_ok(pub, "POST", p));
  for (const char* p : {"/v1/messages", "/v1/models", "/metrics", "/status/full", "/data/holders", "/nodes/ledger"}) CHECK(!net::api_public_ok(pub, "GET", p));
  setenv("SYNCZERO_UI_PUBLIC", "off", 1); CHECK(!net::api_public_ok(pub, "GET", "/ui") && !net::api_public_ok(pub, "GET", "/") && net::api_public_ok(pub, "GET", "/status")); unsetenv("SYNCZERO_UI_PUBLIC");
  for (const char* p : {"/v1/messages", "/v1/chat/completions", "/v1/completions"}) CHECK(!net::api_public_ok(pub, "POST", p));
  CHECK(!net::api_public_ok(pub, "DELETE", "/status"));
  setenv("SYNCZERO_API_PUBLIC", "open", 1); CHECK(net::api_public_ok(pub, "GET", "/ui") && net::api_public_ok(pub, "POST", "/v1/messages"));
  printf("api access: %d checks, %d failed\n", checks, fails); return fails ? 1 : 0;
}
