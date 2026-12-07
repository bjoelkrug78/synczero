// A byte-level BPE tokenizer (docs/DESIGN.md, "Where the training text comes from": step 2 of the order, and path B's first piece). Text becomes a sequence of token IDs and back,
// losslessly, whatever the bytes are:
//   ids 0..255          the bytes themselves (so any input can be encoded, with no "unknown")
//   ids 256 .. 256+M-1  merge i makes token 256+i out of two earlier tokens, the pairs that were most frequent in the training text, in the order they were found
//   id  256+M           the special token "<|endoftext|>" (the line that separates documents in the corpus)
// Everything here is integers and strings: the same text gives the same tokens on every machine, and training is deterministic (ties between pairs are broken by their ids).
// Text is first cut into PIECES that tokens never cross: a word with the space before it, a run of digits, a run of other symbols, a run of white space (bytes >= 0x80 count as
// letters, so UTF-8 words stay together). Merges are learned over the distinct pieces and their counts, so training time depends on the vocabulary of the text, not on its size.
#pragma once
#include <algorithm>
#include <cstdint>
#include <functional>
#include <queue>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#ifndef SWARM_NO_NET   // (the browser's WebAssembly build has no sockets: it needs the tokenizer, not what a model records about it)
#include "data.hpp"
#endif

namespace swarm {
namespace bpe {

inline constexpr const char* kEndOfText = "<|endoftext|>";

inline bool is_letter(unsigned char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80 || c == '_'; }
inline bool is_digit(unsigned char c) { return c >= '0' && c <= '9'; }
inline bool is_space(unsigned char c) { return c == ' ' || c == '\n' || c == '\t' || c == '\r' || c == '\f' || c == '\v'; }

// Cut text into pieces. A piece is a run of letters, or of digits, or of other symbols, with at most one space in front of it; or a run of white space (of which the last space, when
// a word follows, goes with the word). The pieces are views into `text` and cover it completely, in order.
template <class F> inline void for_pieces(std::string_view text, F f) {
  const size_t n = text.size();
  auto cls = [](unsigned char c) { return is_letter(c) ? 1 : is_digit(c) ? 2 : is_space(c) ? 0 : 3; };
  auto run = [&](size_t k) { const int c = cls((unsigned char)text[k]); while (k < n && cls((unsigned char)text[k]) == c) k++; return k; };   // the end of the run of one class that starts at k
  for (size_t i = 0, k; i < n; i = k) {
    if (text[i] == ' ' && i + 1 < n && cls((unsigned char)text[i + 1]) != 0) k = run(i + 1);            // " word", " 123", " !?"
    else if (cls((unsigned char)text[i]) == 0) { k = run(i); if (k < n && text[k - 1] == ' ' && k - 1 > i) k--; }   // white space: its last space belongs to the word after it
    else k = run(i);
    f(text.substr(i, k - i));
  }
}

struct Tokenizer {
  std::vector<std::pair<int, int>> merges;          // merge i: token 256+i = (first, second)
  std::vector<std::string> bytes_of;                // token id -> the bytes it stands for (the special token: its name)
  std::unordered_map<uint64_t, int> rank;           // (first << 32 | second) -> i

  static uint64_t key(int a, int b) { return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b; }
  int vocab() const { return 256 + (int)merges.size() + 1; }
  int end_of_text() const { return 256 + (int)merges.size(); }

  void rebuild() {
    bytes_of.assign(vocab(), ""); rank.clear();
    for (int b = 0; b < 256; b++) bytes_of[b] = std::string(1, (char)b);
    for (size_t i = 0; i < merges.size(); i++) { bytes_of[256 + i] = bytes_of[merges[i].first] + bytes_of[merges[i].second]; rank[key(merges[i].first, merges[i].second)] = (int)i; }
    bytes_of[end_of_text()] = kEndOfText;
  }

  // One piece -> tokens: merge the adjacent pair of lowest rank (the earliest learned) until none is left.
  using Cache = std::unordered_map<std::string, std::vector<int>>;
  void encode_piece(std::string_view piece, std::vector<int>& out, Cache& cache) const {
    const std::string k(piece); auto c = cache.find(k); if (c != cache.end()) { out.insert(out.end(), c->second.begin(), c->second.end()); return; }
    std::vector<int> t; t.reserve(piece.size()); for (unsigned char ch : piece) t.push_back(ch);
    while (t.size() > 1) {
      int best = -1;
      for (size_t i = 0; i + 1 < t.size(); i++) { auto r = rank.find(key(t[i], t[i + 1])); if (r != rank.end() && (best < 0 || r->second < best)) best = r->second; }
      if (best < 0) break;
      const int id = 256 + best; size_t w = 0;                       // replace every occurrence of that pair (left to right)
      for (size_t i = 0; i < t.size();) { if (i + 1 < t.size() && t[i] == merges[best].first && t[i + 1] == merges[best].second) { t[w++] = id; i += 2; } else t[w++] = t[i++]; }
      t.resize(w);
    }
    if (cache.size() < (1u << 20)) cache[k] = t;
    out.insert(out.end(), t.begin(), t.end());
  }

  // Text -> tokens. The document separator "<|endoftext|>" becomes its own token (when special is true).
  std::vector<int> encode(std::string_view text, bool special = true) const {
    std::vector<int> out; out.reserve(text.size() / 3 + 8); const std::string_view eot(kEndOfText); Cache cache;
    size_t i = 0;
    while (i < text.size()) {
      size_t j = special ? text.find(eot, i) : std::string_view::npos; const size_t stop = j == std::string_view::npos ? text.size() : j;
      for_pieces(text.substr(i, stop - i), [&](std::string_view p) { encode_piece(p, out, cache); });
      if (j == std::string_view::npos) break;
      out.push_back(end_of_text()); i = j + eot.size();
    }
    return out;
  }
  std::string decode(const std::vector<int>& ids) const { std::string s; for (int id : ids) if (id >= 0 && id < (int)bytes_of.size()) s += bytes_of[id]; return s; }
  std::string token_bytes(int id) const { return id >= 0 && id < (int)bytes_of.size() ? bytes_of[id] : std::string(); }

  // The file: a line "synczero-bpe 1", a line with the number of merges, then one line per merge "first second". Plain text, so it can be read and diffed.
  std::string serialize() const { std::ostringstream o; o << "synczero-bpe 1\n" << merges.size() << "\n"; for (auto& m : merges) o << m.first << ' ' << m.second << "\n"; return o.str(); }
  static bool parse(const std::string& s, Tokenizer& t) {
    std::istringstream in(s); std::string magic; int ver = 0; size_t n = 0; if (!(in >> magic >> ver >> n) || magic != "synczero-bpe" || ver != 1 || n > (1u << 20)) return false;
    t = Tokenizer(); for (size_t i = 0; i < n; i++) { int a, b; if (!(in >> a >> b) || a < 0 || b < 0 || a >= 256 + (int)i || b >= 256 + (int)i) return false; t.merges.push_back({a, b}); }
    t.rebuild(); return true;
  }
#ifndef SWARM_NO_NET
  std::string hash() const { return data::content_hash(serialize()); }   // what a model records about its tokenizer
#endif
  // The same thing on one line without spaces ("<merges>:<a>,<b>;<a>,<b>;..."): how the swarm's replicated state carries it.
  std::string to_line() const { std::string s = std::to_string(merges.size()) + ":"; for (auto& m : merges) { s += std::to_string(m.first); s += ','; s += std::to_string(m.second); s += ';'; } return s; }
  static bool from_line(const std::string& s, Tokenizer& t) {
    const size_t c = s.find(':'); if (c == std::string::npos || c == 0 || c > 8) return false; const size_t n = strtoul(s.c_str(), nullptr, 10); if (n > (1u << 20)) return false;
    t = Tokenizer(); const char* p = s.c_str() + c + 1;
    for (size_t i = 0; i < n; i++) { char* e = nullptr; const long a = strtol(p, &e, 10); if (e == p || *e != ',') return false; p = e + 1; const long b = strtol(p, &e, 10); if (e == p || *e != ';') return false; p = e + 1;
      if (a < 0 || b < 0 || a >= 256 + (long)i || b >= 256 + (long)i) return false; t.merges.push_back({(int)a, (int)b}); }
    t.rebuild(); return true;
  }
};

// ---- training windows over tokens (docs/DESIGN.md, "How tokens would reach the model") ------------------------------------------------------------------------------------------------
// A training window is T+1 consecutive tokens. The corpus is stored as TEXT (the tokenizer can change without touching it), so a window is found from a byte offset and tokenized on the spot -
// by whoever fetches it: the single-process trainer from its memory, the first hop of a pipeline from the chunks. Both must get the same tokens, so the rule is written down once:
//   * the span is the bytes [start-1, start-1+S) of the corpus (the byte before the start is part of it: whether a piece begins at `start` depends on it), S = span_bytes(T)
//   * the window begins at the first byte of the span, from the second on, where a piece SURELY begins (a boundary that the byte before and the byte itself decide: see sure_boundary);
//     at corpus start (start = 0) it begins at byte 0
//   * the end of the span may cut a piece or the end-of-text marker in two: everything from the last complete piece on is dropped before tokenizing
//   * the first T+1 tokens are the window; a span too poor in tokens is filled up with end-of-text tokens (it never happens in text with fewer than 16 bytes per token)
// What is left is exactly the tokenization of the whole corpus, from that piece on (tests/test_bpe.cpp checks it against random corpora).
inline int span_bytes(int T) { return 16 * (T + 1) + 64; }
inline int char_class(unsigned char c) { return is_letter(c) ? 1 : is_digit(c) ? 2 : is_space(c) ? 0 : 3; }
// Does a piece surely begin at `cur`, given the byte before it? (Always, when the byte before is not white space and is of another class; the two boundaries INSIDE the end-of-text marker are left out:
// a window must not begin in the middle of "<|endoftext|>".)
inline bool sure_boundary(unsigned char prev, unsigned char cur) {
  if (is_space(prev) || char_class(prev) == char_class(cur)) return false;
  if ((prev == '|' && cur == 'e') || (prev == 't' && cur == '|')) return false;
  return true;
}
// span[0..n): the bytes of the corpus from start-1 (has_prev) or from 0 (start = 0). Writes the window's tokens (need of them) to out and returns the number of corpus bytes they cover (for bits per byte).
inline size_t window_tokens(const Tokenizer& tk, std::string_view span, bool has_prev, size_t need, std::vector<int>& out) {
  out.clear(); size_t i = 0;
  if (has_prev) { i = 1; while (i < span.size() && i < 65 && !sure_boundary((unsigned char)span[i - 1], (unsigned char)span[i])) i++; if (i >= span.size() || i >= 65) i = std::min<size_t>(1, span.size()); }
  size_t end = span.size();
  { const std::string_view eot(kEndOfText); for (size_t k = std::min<size_t>(eot.size() - 1, end - std::min(end, i)); k >= 1; k--) if (span.substr(end - k) == eot.substr(0, k)) { end -= k; break; } }   // a marker cut in two
  if (end > i) { size_t last = i; for_pieces(span.substr(i, end - i), [&](std::string_view p) { last = (size_t)(p.data() - span.data()); }); end = last; }                      // the last piece may be cut
  std::vector<int> toks = tk.encode(span.substr(std::min(i, end), end - std::min(i, end)));
  size_t bytes = 0; for (size_t k = 0; k < toks.size() && k < need; k++) { out.push_back(toks[k]); bytes += tk.bytes_of[toks[k]].size(); }
  while (out.size() < need) out.push_back(tk.end_of_text());
  return bytes;
}

// Learn `vocab_size - 257` merges from `text` (the vocabulary is 256 bytes + merges + the end-of-text token; vocab_size is that total, at least 257). Deterministic: the most frequent pair
// first, ties by the smaller pair of ids. A pair must occur at least min_count times to be merged.
inline Tokenizer train(std::string_view text, int vocab_size, long min_count = 2, const std::function<void(int, int)>& progress = nullptr) {
  Tokenizer tk; const int want = std::max(0, vocab_size - 257);
  // distinct pieces and how often each occurs (the end-of-text marker splits documents: it is not text)
  std::unordered_map<std::string, long> counts; const std::string_view eot(kEndOfText); size_t i = 0;
  while (i < text.size()) {
    size_t j = text.find(eot, i); const size_t stop = j == std::string_view::npos ? text.size() : j;
    for_pieces(text.substr(i, stop - i), [&](std::string_view p) { counts[std::string(p)]++; });
    if (j == std::string_view::npos) break; i = j + eot.size();
  }
  struct Word { std::vector<int> t; long n; };
  std::vector<std::string> keys; keys.reserve(counts.size()); for (auto& kv : counts) keys.push_back(kv.first);
  std::sort(keys.begin(), keys.end());                                  // a fixed order: the result must not depend on the hash table
  std::vector<Word> words; words.reserve(keys.size());
  for (auto& k : keys) { Word w; w.n = counts[k]; for (unsigned char c : k) w.t.push_back(c); words.push_back(std::move(w)); }
  std::unordered_map<uint64_t, long> pc; std::unordered_map<uint64_t, std::vector<int>> where;   // pair -> its count; pair -> the words that contain it
  auto add_pairs = [&](int wi) { const auto& t = words[wi].t; for (size_t k = 0; k + 1 < t.size(); k++) { const uint64_t p = Tokenizer::key(t[k], t[k + 1]); pc[p] += words[wi].n; auto& v = where[p]; if (v.empty() || v.back() != wi) v.push_back(wi); } };
  for (int wi = 0; wi < (int)words.size(); wi++) add_pairs(wi);
  using Entry = std::pair<long, uint64_t>;                              // (count, pair): the heap's top is the highest count, then the SMALLEST pair
  auto cmp = [](const Entry& a, const Entry& b) { return a.first != b.first ? a.first < b.first : a.second > b.second; };
  std::priority_queue<Entry, std::vector<Entry>, decltype(cmp)> heap(cmp); for (auto& kv : pc) heap.push({kv.second, kv.first});
  while ((int)tk.merges.size() < want && !heap.empty()) {
    Entry top = heap.top(); heap.pop(); auto it = pc.find(top.second);
    if (it == pc.end() || it->second != top.first) { if (it != pc.end() && it->second >= min_count) heap.push({it->second, top.second}); continue; }   // stale: the count changed since it was pushed
    if (top.first < min_count) break;
    const int a = (int)(top.second >> 32), b = (int)(top.second & 0xffffffffu), id = 256 + (int)tk.merges.size(); tk.merges.push_back({a, b});
    std::vector<int> touched = where[top.second]; pc.erase(top.second); where.erase(top.second);
    for (int wi : touched) {
      auto& t = words[wi].t; const long n = words[wi].n; bool has = false; for (size_t k = 0; k + 1 < t.size(); k++) if (t[k] == a && t[k + 1] == b) { has = true; break; } if (!has) continue;
      for (size_t k = 0; k + 1 < t.size(); k++) { const uint64_t p = Tokenizer::key(t[k], t[k + 1]); auto f = pc.find(p); if (f != pc.end()) f->second -= n; }   // take the word's pairs out ...
      size_t w = 0; for (size_t k = 0; k < t.size();) { if (k + 1 < t.size() && t[k] == a && t[k + 1] == b) { t[w++] = id; k += 2; } else t[w++] = t[k++]; } t.resize(w);
      for (size_t k = 0; k + 1 < t.size(); k++) { const uint64_t p = Tokenizer::key(t[k], t[k + 1]); long& c = pc[p]; c += n; auto& v = where[p]; if (v.empty() || v.back() != wi) v.push_back(wi); heap.push({c, p}); }   // ... and put the new ones in
    }
    if (progress && tk.merges.size() % 256 == 0) progress((int)tk.merges.size(), want);
  }
  tk.rebuild(); return tk;
}

}  // namespace bpe
}  // namespace swarm
