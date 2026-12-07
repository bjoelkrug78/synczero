#include <cstdio>
#include "numerics.hpp"
int main() {
  using namespace swarm;
  printf("%016llx %016llx %016llx\n", (unsigned long long)numerics_fingerprint(), (unsigned long long)numerics_fingerprint_llama(), (unsigned long long)numerics_fingerprint_moe());
  return 0;
}
