// Where a public IP address is, roughly (a city, rounded to 0.1 degree = about 11 km), so that nodes and browsers need not say where they are.
// The LEADER asks a free geo-IP web service (plain HTTP, ip-api.com) once per address and remembers the answer; nobody else sees the addresses.
// Off with SYNCZERO_NO_GEOIP=1. A node's own --location always wins. Private and loopback addresses are never sent anywhere.
#pragma once
#include "net.hpp"
#include <map>
#include <mutex>
#include <thread>
#include <cmath>
namespace swarm { namespace geoip {
struct Place { bool known = false; double lat = 0, lon = 0; std::string name; };
inline bool enabled() { const char* e = getenv("SYNCZERO_NO_GEOIP"); return !(e && *e && std::string(e) != "0"); }
inline std::string host() { const char* e = getenv("SYNCZERO_GEOIP_HOST"); return e && *e ? e : "ip-api.com:80"; }
inline bool valid_ip(const std::string& s) { int a, b, c, d; char x; return sscanf(s.c_str(), "%d.%d.%d.%d%c", &a, &b, &c, &d, &x) == 4 && a >= 0 && a < 256 && b >= 0 && b < 256 && c >= 0 && c < 256 && d >= 0 && d < 256; }
inline Place parse(const std::string& body) {
  Place p; if (body.find("\"status\":\"success\"") == std::string::npos) return p;
  auto num = [&](const char* k, double& v) { size_t i = body.find(std::string("\"") + k + "\":"); if (i == std::string::npos) return false; v = atof(body.c_str() + i + strlen(k) + 3); return true; };
  auto str = [&](const char* k) { size_t i = body.find(std::string("\"") + k + "\":\""); if (i == std::string::npos) return std::string(); i += strlen(k) + 4; size_t j = body.find('"', i); return j == std::string::npos ? std::string() : body.substr(i, j - i); };
  if (!num("lat", p.lat) || !num("lon", p.lon)) return p;
  p.lat = std::round(p.lat * 10) / 10; p.lon = std::round(p.lon * 10) / 10;
  std::string city = str("city"), cc = str("countryCode"); for (auto& ch : city) if (ch == ' ') ch = '_';
  p.name = city.empty() ? cc : cc.empty() ? city : city + "," + cc; for (auto& ch : p.name) if (ch == '"' || ch == '\\' || (unsigned char)ch < 32) ch = '_';
  p.known = true; return p;
}
class Resolver {
 public:
  Place get(const std::string& ip) {
    if (!enabled() || !valid_ip(ip) || net::private_address(ip) || ip.rfind("127.", 0) == 0) return Place();
    std::lock_guard<std::mutex> lk(mu_);
    auto it = c_.find(ip); if (it != c_.end() && (it->second.p.known || it->second.tries >= 4)) return it->second.p;
    Place cur = it == c_.end() ? Place() : it->second.p;
    if (running_ || c_.size() > 20000) return cur;
    const double t = (double)time(nullptr); if (t - last_ < 2) return cur;
    last_ = t; running_ = true; c_[ip].tries++;
    std::thread([this, ip] { Place p; try { p = parse(net::http_call(host(), "GET", "/json/" + ip + "?fields=status,lat,lon,city,countryCode")); } catch (std::exception&) {}
      std::lock_guard<std::mutex> lk2(mu_); c_[ip].p = p; running_ = false; }).detach();
    return cur;
  }
 private:
  struct Entry { Place p; int tries = 0; };
  std::mutex mu_; std::map<std::string, Entry> c_; bool running_ = false; double last_ = 0;
};
inline Resolver& shared() { static Resolver r; return r; }
} }
