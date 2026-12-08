// Token accounts (src/accounts.hpp): everyone starts at zero; credits (integrated work) grow the balance; spending takes the cost or is refused with what is left; a refund gives the unused part back; the book survives a save and a load;
// idle empty accounts are dropped.
#include <cstdio>
#include <filesystem>
#include <unistd.h>
#include "accounts.hpp"
using namespace swarm;
static int fails = 0, checks = 0;
#define CHECK(c) do { checks++; if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
int main() {
  AccountBook b; double rem = -1;
  CHECK(b.balance("web:a") == 0 && b.size() == 0);                                   // nobody has anything, and nobody is known
  CHECK(!b.spend("web:a", 1, rem, 100) && rem == 0);                                  // an unknown ID cannot pay
  b.credit("web:a", "web", 500, 100); b.credit("web:a", "web", 250, 110); b.credit("node1", "node", 40, 120);
  CHECK(b.balance("web:a") == 750 && b.balance("node1") == 40 && b.size() == 2 && b.earned_total() == 790);
  b.credit("web:a", "web", 0, 130); b.credit("web:a", "web", -5, 130); b.credit("", "web", 5, 130); CHECK(b.balance("web:a") == 750 && b.size() == 2);   // nothing for nothing, nothing for nobody
  CHECK(b.spend("web:a", 300, rem, 200) && rem == 450 && b.balance("web:a") == 450);
  CHECK(!b.spend("web:a", 451, rem, 210) && rem == 450 && b.balance("web:a") == 450);   // refused: not a token taken
  CHECK(!b.spend("node1", 41, rem, 210) && rem == 40);
  b.refund("web:a", 120); CHECK(b.balance("web:a") == 570); b.refund("nobody", 50); CHECK(b.size() == 2);
  Account a; CHECK(b.get("web:a", a) && a.kind == "web" && a.packages == 2 && a.requests == 1 && a.refused == 1 && a.earned == 750 && a.spent == 180 && a.first == 100);
  const std::string f = "/tmp/synczero_test_accounts_" + std::to_string((long)getpid()) + ".json"; b.save(f, 300);
  AccountBook c; c.load(f); CHECK(c.size() == 2 && c.balance("web:a") == 570 && c.balance("node1") == 40 && c.earned_total() == 790 && c.spent_total() == 180);
  c.credit("old", "web", 0.5, 1000); c.save(f, 1000 + 91LL * 86400); CHECK(c.size() == 2 || c.size() == 3);   // (an account with less than one token that has been idle for 90 days is dropped; the others have a balance)
  AccountBook d; d.load(f); CHECK(d.balance("old") == 0 && d.balance("web:a") == 570);
  std::filesystem::remove(f); printf("%d checks, %d failed\n", checks, fails); return fails ? 1 : 0;
}
