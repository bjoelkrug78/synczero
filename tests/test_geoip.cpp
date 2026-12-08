#include "../src/geoip.hpp"
#include <cstdio>
using namespace swarm;
int main() {
  int bad = 0; auto chk = [&](bool c, const char* m) { printf("%s %s\n", c ? "ok  " : "FAIL", m); if (!c) bad++; };
  geoip::Place p = geoip::parse("{\"status\":\"success\",\"countryCode\":\"US\",\"city\":\"Aliso Viejo\",\"lat\":33.5857,\"lon\":-117.733}");
  chk(p.known && p.lat == 33.6 && p.lon == -117.7 && p.name == "Aliso_Viejo,US", "answer parsed, rounded to 0.1 degree, name in one word");
  chk(!geoip::parse("{\"status\":\"fail\",\"message\":\"reserved range\"}").known, "a failed answer is unknown");
  chk(!geoip::parse("garbage").known, "garbage is unknown");
  chk(!geoip::shared().get("10.0.0.5").known && !geoip::shared().get("127.0.0.1").known && !geoip::shared().get("not an ip").known, "private, loopback and invalid addresses are never looked up");
  return bad ? 1 : 0;
}
