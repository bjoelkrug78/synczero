#include "../src/islands.hpp"
#include <cstdio>
using namespace swarm; using namespace swarm::islands;
int main() {
  int bad = 0; auto chk = [&](bool c, const char* m) { printf("%s %s\n", c ? "ok  " : "FAIL", m); if (!c) bad++; };
  const std::string key(64, 'a'), key2(64, 'b');
  std::map<std::string, double> m{{"web:abcd1234efgh", 700}, {key, 300}, {"junk id", 50}, {"web:x", 40}, {key2, 0.2}};
  const std::string a = make_attr(m);
  chk(a.find("junk") == std::string::npos && a.find("web:x=") == std::string::npos && a.find(key2) == std::string::npos, "make_attr drops invalid ids and amounts below 1");
  auto r = parse_attr(a, 1000); double sum = 0; for (auto& x : r) sum += x.second;
  chk(r.size() == 2 && std::abs(sum - 1000) < 1e-6, "parse_attr keeps the two valid contributors");
  r = parse_attr(a, 500); sum = 0; for (auto& x : r) sum += x.second;
  chk(std::abs(sum - 500) < 1e-6, "the credited tokens never exceed the arrival's own tokens (scaled down)");
  chk(parse_attr("evil=99999999999999|=5|web:abcd1234efgh=-4", 100).empty(), "garbage, empty names and negatives are ignored");
  std::map<std::string, double> got; auto earn = [&](const std::string& w, double t) { got[w] += t; };
  credit_who(earn, key2, a, 1000, 0.5);
  chk(got.size() == 2 && std::abs(got["web:abcd1234efgh"] - 350) < 1e-6 && got.count(key2) == 0, "an aggregator's arrival credits the browsers behind it (times the stale weight), not the aggregator");
  got.clear(); credit_who(earn, "web:abcd1234efgh", a, 1000, 1.0);
  chk(got.size() == 1 && got.count("web:abcd1234efgh") && std::abs(got["web:abcd1234efgh"] - 1000) < 1e-6, "a browser cannot attribute work to others: it is credited itself");
  got.clear(); credit_who(earn, key, "", 400, 1.0);
  chk(got.size() == 1 && std::abs(got[key] - 400) < 1e-6, "without attribution the pusher is credited");
  return bad ? 1 : 0;
}
