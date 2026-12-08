// TOKEN ACCOUNTS (docs/DESIGN.md, "Fair use"): the swarm is used with tokens that were EARNED by helping to train it.
// Everyone who takes part - a node run from the command line, a browser that opened the helper page - has an account, by its ID, that starts at ZERO. Every work package of theirs that is integrated into the training (a training step a
// node computed with its shards, an update an island or a browser sent that the shard holders applied) pays `earn_rate` tokens per training token, discounted by how old the update was (the same weight it had in the model). A request
// to the model costs      generated tokens + prompt_cost * prompt tokens      (reserved from max_tokens up front, the unused rest is given back) and is paid from the account: with too little in it the request is refused and says how to earn more.
// No rates per second, no shares of a capacity: what a participant may use is what it has given. The owner and the operator of the machine that leads the swarm are not limited.
#pragma once
#include <algorithm>
#include <chrono>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include "json.hpp"
#include "os.hpp"

namespace swarm {

struct Account { std::string kind; double balance = 0, earned = 0, spent = 0; long packages = 0, requests = 0, refused = 0; long long first = 0, last = 0; };

class AccountBook {
 public:
  static long long unix_s() { return (long long)std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count(); }
  // A work package of `tokens` (already weighted) was integrated: the account grows by it. Accounts are made on the first credit.
  void credit(const std::string& id, const std::string& kind, double tokens, long long now = unix_s()) {
    if (id.empty() || !(tokens > 0)) return; std::lock_guard<std::mutex> lk(mu_); if (a_.size() >= kMax && !a_.count(id)) return;
    Account& a = a_[id]; if (a.first == 0) { a.first = now; a.kind = kind; } a.last = now; a.balance += tokens; a.earned += tokens; a.packages++; earned_total_ += tokens; dirty_ = true;
  }
  // Pay for a request: true (and the cost is taken) if the account holds it, else false and `remaining` says what it has. An unknown ID has nothing.
  bool spend(const std::string& id, double cost, double& remaining, long long now = unix_s()) {
    std::lock_guard<std::mutex> lk(mu_); auto it = a_.find(id); if (it == a_.end()) { remaining = 0; return false; } Account& a = it->second;
    if (a.balance + 1e-9 < cost) { a.refused++; remaining = a.balance; dirty_ = true; return false; }
    a.balance -= cost; a.spent += cost; a.requests++; a.last = now; remaining = a.balance; spent_total_ += cost; dirty_ = true; return true;
  }
  void refund(const std::string& id, double tokens) {   // the generation ended early: the unused part of what was reserved goes back
    if (!(tokens > 0)) return; std::lock_guard<std::mutex> lk(mu_); auto it = a_.find(id); if (it == a_.end()) return;
    it->second.balance += tokens; it->second.spent = std::max(0.0, it->second.spent - tokens); spent_total_ = std::max(0.0, spent_total_ - tokens); dirty_ = true;
  }
  double balance(const std::string& id) { std::lock_guard<std::mutex> lk(mu_); auto it = a_.find(id); return it == a_.end() ? 0.0 : it->second.balance; }
  bool get(const std::string& id, Account& out) { std::lock_guard<std::mutex> lk(mu_); auto it = a_.find(id); if (it == a_.end()) return false; out = it->second; return true; }
  std::map<std::string, Account> snapshot() { std::lock_guard<std::mutex> lk(mu_); return a_; }
  size_t size() { std::lock_guard<std::mutex> lk(mu_); return a_.size(); }
  double earned_total() { std::lock_guard<std::mutex> lk(mu_); return earned_total_; }
  double spent_total() { std::lock_guard<std::mutex> lk(mu_); return spent_total_; }
  // On disk (JSON, atomically). Accounts that have been idle for 90 days with nothing in them are dropped.
  void save(const std::string& path, long long now = unix_s()) {
    std::lock_guard<std::mutex> lk(mu_); Json o = Json::object();
    for (auto it = a_.begin(); it != a_.end();) { if (it->second.balance < 1 && now - it->second.last > 90LL * 86400) { it = a_.erase(it); continue; } const Account& a = it->second;
      o.set(it->first, Json::object().set("kind", a.kind).set("balance", a.balance).set("earned", a.earned).set("spent", a.spent).set("packages", (double)a.packages).set("requests", (double)a.requests).set("refused", (double)a.refused).set("first", (double)a.first).set("last", (double)a.last)); ++it; }
    const std::string tmp = path + ".tmp"; { std::ofstream f(tmp); f << Json::object().set("accounts", o).set("earned_total", earned_total_).set("spent_total", spent_total_).dump(); } os::rename(tmp, path); dirty_ = false;
  }
  void load(const std::string& path) {
    std::ifstream f(path); if (!f) return; std::string txt((std::istreambuf_iterator<char>(f)), {}); Json j; try { j = Json::parse(txt); } catch (std::exception&) { return; }
    std::lock_guard<std::mutex> lk(mu_); a_.clear();
    for (auto& [id, v] : j.get("accounts").o) { Account a; a.kind = v.get("kind").s; a.balance = v.get("balance").num(); a.earned = v.get("earned").num(); a.spent = v.get("spent").num(); a.packages = (long)v.get("packages").num(); a.requests = (long)v.get("requests").num(); a.refused = (long)v.get("refused").num(); a.first = (long long)v.get("first").num(); a.last = (long long)v.get("last").num(); a_[id] = a; }
    earned_total_ = j.get("earned_total").num(); spent_total_ = j.get("spent_total").num(); dirty_ = false;
  }
  bool dirty() { std::lock_guard<std::mutex> lk(mu_); return dirty_; }
 private:
  static constexpr size_t kMax = 200000;   // accounts: a limit against a flood of made-up IDs
  std::mutex mu_; std::map<std::string, Account> a_; double earned_total_ = 0, spent_total_ = 0; bool dirty_ = false;
};

}  // namespace swarm
