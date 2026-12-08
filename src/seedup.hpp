// THE SEED SETS ITSELF UP (docs/ZERO-CONFIG.md, "The seed"): `synczero seed` on the computer that will be the first node of the swarm. From what the computer has it chooses the model's shape, learns a tokenizer from a mix of text
// (Wikipedia, FineWeb-Edu, Cosmopedia: stories, textbooks, maths), creates the swarm, and from then on the node feeds the corpus by itself. This header is the part that is arithmetic and lists: what the computer may give, which
// model it can hold, which text sources in which proportions, and which computer is the owner's own Raspberry Pi (so that its public address is known without being told).
#pragma once
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <thread>
#include "os.hpp"
#include <cstdint>
#include <string>
#include <vector>
#ifndef _WIN32
#include <arpa/inet.h>
#include <ifaddrs.h>
#include <netinet/in.h>
#endif

namespace swarm::seedup {

// What the seed may use: half of the computer's threads, memory and free disk (at least 1 thread; the disk leaves a quarter of itself alone however large it is: a seed that fills a disk is no good to anybody).
struct Budget { int threads = 1; size_t ram = 0, disk = 0; };
inline Budget budget_for(unsigned hw_threads, size_t ram_total, size_t disk_free) {
  Budget b; b.threads = std::max(1, (int)(hw_threads / 2)); b.ram = ram_total ? ram_total / 2 : (1ull << 30); b.disk = disk_free ? disk_free / 2 : (8ull << 30);
  b.disk = std::max<size_t>(b.disk, 1ull << 30); return b;
}

// The model the seed can hold, by the memory it may use. Training keeps weights, gradients and Adam's moments (16 bytes a parameter) and the activations in RAM, so the parameters stay a small part of it; the model GROWS by itself
// later (more blocks when more training at this size no longer helps and there is room; the width and the experts by `ctl grow`), so the start is small. The vocabulary is fixed for good: it goes with the size.
struct Shape { const char* tier; int d, layers, heads, kv_heads, ctx, vocab; size_t tokenizer_bytes; const char* piece; };
inline Shape shape_for(size_t ram_quota) {
  if (ram_quota < (3ull << 30))  return {"small",  256, 6,  8, 2, 256, 8192,  60ull << 20, "64M"};     // a Raspberry Pi 400 (4 GB, half of it): ~14 million parameters
  if (ram_quota < (12ull << 30)) return {"medium", 384, 8,  6, 2, 256, 16384, 150ull << 20, "128M"};    // a desktop: ~35 million
  return                                {"large",  768, 12, 12, 4, 512, 32768, 600ull << 20, "256M"};   // a big machine: ~135 million
}

// The text: the sources of scripts/corpus_feed.py, by name, and in which proportion (by bytes of text) they are fed. Licenses: Wikipedia CC BY-SA / GFDL, FineWeb-Edu ODC-By, Cosmopedia Apache-2.0 (`synczero data sources` says it).
struct Source { const char* name; int share; const char* tok_dataset; const char* tok_file; };
inline std::vector<Source> sources() {
  return {{"wikipedia", 25, "wikimedia/wikipedia", "20231101.en/train-00000-of-00041.parquet"},
          {"fineweb-edu", 35, "HuggingFaceFW/fineweb-edu", "sample/10BT/000_00000.parquet"},
          {"cosmopedia-stories", 10, "HuggingFaceTB/cosmopedia", "data/stories/train-00000-of-00043.parquet"},
          {"cosmopedia-textbooks", 15, "HuggingFaceTB/cosmopedia", "data/khanacademy/train-00000-of-00001.parquet"},
          {"cosmopedia-math", 15, "HuggingFaceTB/cosmopedia", "data/auto_math_text/train-00000-of-00018.parquet"}};
}
inline std::string feed_sources() { std::string s; for (auto& x : sources()) s += (s.empty() ? "" : ",") + std::string(x.name); return s; }
inline std::string feed_ratio() { std::string s; for (auto& x : sources()) s += (s.empty() ? "" : ",") + std::string(x.name) + "=" + std::to_string(x.share); return s; }

// The owner's own seed: the computer that has the local address 10.0.0.200 is the Raspberry Pi behind the router that forwards 7100, 7000 and 7080 from 76.103.39.114: it says so to the others without being told.
inline std::string known_public_address() {
#ifndef _WIN32
  ifaddrs* ifa = nullptr; std::string out; if (getifaddrs(&ifa) != 0) return "";
  for (ifaddrs* p = ifa; p; p = p->ifa_next) { if (!p->ifa_addr || p->ifa_addr->sa_family != AF_INET) continue; char b[INET_ADDRSTRLEN]; inet_ntop(AF_INET, &((sockaddr_in*)p->ifa_addr)->sin_addr, b, sizeof b); if (std::string(b) == "10.0.0.200") out = "76.103.39.114"; }
  freeifaddrs(ifa); return out;
#else
  return "";
#endif
}

// ---- small helpers for running the scripts the seed uses (python, scripts/hf_fetch.py, corpus_feed.py, mix_text.py) ----
inline std::string path_find(const std::string& name) {   // the first executable of that name on $PATH
  const char* p = getenv("PATH"); if (!p) return ""; std::string s = p, cur; 
#ifdef _WIN32
  const char sep = ';'; const std::string ext = ".exe";
#else
  const char sep = ':'; const std::string ext = "";
#endif
  for (size_t i = 0; i <= s.size(); i++) { if (i == s.size() || s[i] == sep) { if (!cur.empty()) { std::error_code ec; const std::string f = cur + "/" + name + ext; if (std::filesystem::is_regular_file(f, ec)) return f; } cur.clear(); } else cur += s[i]; }
  return "";
}
inline std::string find_script(const std::string& name) {   // next to the program (a release: scripts/), one level up (a build directory), or in the current directory
  namespace fs = std::filesystem; const fs::path ex = fs::path(os::exe_path()).parent_path(); std::error_code ec;
  for (const fs::path& d : {ex / "scripts", ex / ".." / "scripts", fs::path("scripts")}) if (fs::exists(d / name, ec)) return (d / name).string();
  return "";
}
inline int run_logged(const std::string& exe, const std::vector<std::string>& args, const std::string& log) {   // runs it, waits, returns its exit code (-1: could not start); its output goes to the log
  std::vector<std::string> v = {exe}; v.insert(v.end(), args.begin(), args.end()); const long pid = os::spawn(exe, v, {log, true}); if (pid <= 0) return -1;
  int rc = -1; while (!os::reap(pid, &rc)) std::this_thread::sleep_for(std::chrono::milliseconds(200)); return rc;
}

}  // namespace swarm::seedup
