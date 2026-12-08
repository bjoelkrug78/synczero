// The seed list (src/seeds.hpp): the order candidates are tried in, no repeats, comments, adding and removing the owner's own, the peers file, and how an entry is split into host and port.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <unistd.h>
#include "seeds.hpp"
using namespace swarm;
static int fails = 0, checks = 0;
#define CHECK(c) do { checks++; if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
int main() {
  const std::string home = "/tmp/synczero_test_seeds_" + std::to_string((long)getpid()); std::filesystem::remove_all(home); std::filesystem::create_directories(home); setenv("HOME", home.c_str(), 1); unsetenv("SYNCZERO_SEEDS");
  { const auto c = seeds::candidates(); CHECK(c.size() == seeds::builtin().size() && c[0] == "10.0.0.200"); }                                      // nothing of the owner's: the built-in seeds
  CHECK(seeds::add_user_seed("seed.example.org:7100")); CHECK(!seeds::add_user_seed("seed.example.org:7100")); { const auto c = seeds::candidates(); CHECK(c[0] == "seed.example.org:7100" && c[1] == "10.0.0.200"); }   // the owner's own first
  setenv("SYNCZERO_SEEDS", "1.2.3.4:7100, 10.0.0.200", 1); { const auto c = seeds::candidates(); CHECK(c[0] == "1.2.3.4:7100" && c[1] == "10.0.0.200" && c[2] == "seed.example.org:7100"); int n = 0; for (auto& x : c) n += x == "10.0.0.200"; CHECK(n == 1); }   // the environment before the file; no repeats
  unsetenv("SYNCZERO_SEEDS"); CHECK(seeds::remove_user_seed("seed.example.org:7100")); CHECK(!seeds::remove_user_seed("seed.example.org:7100")); CHECK(seeds::candidates()[0] == "10.0.0.200");
  { std::ofstream f(seeds::user_file()); f << "# my seeds\n\n  8.8.8.8:7100   # a comment\nsynczero://9.9.9.9:7100/abcd\n"; } { const auto c = seeds::candidates(); CHECK(c[0] == "8.8.8.8:7100" && c[1] == "synczero://9.9.9.9:7100/abcd"); }
  seeds::save_peers({"5.5.5.5:7100", "6.6.6.6:7100", "10.0.0.200"}); { const auto c = seeds::candidates(); CHECK(c.back() == "6.6.6.6:7100" && c[c.size() - 2] == "5.5.5.5:7100"); int n = 0; for (auto& x : c) n += x == "10.0.0.200"; CHECK(n == 1); }   // the peers come last
  { std::vector<std::string> many; for (int i = 0; i < 40; i++) many.push_back("7.7.7." + std::to_string(i) + ":7100"); seeds::save_peers(many); CHECK(seeds::read_lines(seeds::peers_file()).size() == 16); }
  std::string h; int p = 0; CHECK(seeds::host_port("10.0.0.200", h, p) && h == "10.0.0.200" && p == 7080); CHECK(seeds::host_port("seed.example.org:7100", h, p) && h == "seed.example.org" && p == 7100);
  CHECK(seeds::host_port("synczero://1.2.3.4:7101/KEY", h, p) && h == "1.2.3.4" && p == 7101); CHECK(!seeds::host_port("", h, p));
  std::filesystem::remove_all(home); printf("%d checks, %d failed\n", checks, fails); return fails ? 1 : 0;
}
