#!/bin/bash
# The full regression, on a FROZEN COPY of the committed tree (so that editing the working copy while it runs cannot change what is tested): build, every unit test (ctest), then every demo in tests/ one after
# the other (they use fixed ports: never two at once, never next to another swarm), plus the variants with the Llama-style blocks. About 80 minutes. Results: $REG/results.txt (one line per run), logs in $REG/logs.
#   tests/regression.sh            all of it           REF=main  the commit or branch to test (default: the checked-out one)           CXX=/path/to/clang++  the compiler (default: clang++)   REG=/tmp/dir  where it works      ONLY="growth_demo dtrain_demo"  only these demos
# bash reads a script as it runs: editing this file during a regression (as a commit or a merge does) would break the run half way. So the script runs from a COPY of itself.
if [ -z "$REG_SELF_COPY" ]; then T0=$(mktemp /tmp/regression.XXXXXX.sh); cp "$0" "$T0"; REG_SRC=$(cd "$(dirname "$0")/.." && pwd); export REG_SELF_COPY=1 REG_SRC; exec bash "$T0" "$@"; fi
SRC=${REG_SRC:-$(cd "$(dirname "$0")/.." && pwd)}; REG=${REG:-/tmp/synczero_regression}; R=$REG/src; REF=${REF:-HEAD}   # REF: the commit or branch to test (default: the one checked out)
rm -rf "$REG"; mkdir -p "$R" "$REG/logs"; git -C "$SRC" archive "$REF" | tar -x -C "$R" || exit 1; git -C "$SRC" rev-parse "$REF" > "$REG/commit"
export SYNCZERO_NO_INT8=1   # (the demos that compare the swarm's answers with a float32 model must not depend on whether the int8 serving copies were ready yet; tests/int8_demo.sh switches them on)
export SYNCZERO_NO_HELPERS=1   # (v0.8.1: replication is automatic and a standing run uses every complete copy by default; the demos that compare the swarm bit for bit with one machine, or count copies, must not depend on that: tests/helpers_demo.sh switches it on)
export SYNCZERO_FREE_ASKS=1   # (v0.9.2: questions cost tokens a node has earned; the demos that ask the swarm questions must not depend on that: tests/accounts_demo.sh unsets this)
export SYNCZERO_NO_GEOIP=1
export SYNCZERO_NO_UPNP=1   # (no demo ever asks a real router to forward a port; tests/upnp_demo.sh uses a fake gateway and unsets it)
res() { echo "$1" | tee -a "$REG/results.txt"; }
cd "$R" && mkdir build && cd build && (cmake .. -DCMAKE_CXX_COMPILER="${CXX:-$(command -v clang++ || command -v g++)}" > "$REG/logs/cmake.log" 2>&1 && make -j8 > "$REG/logs/make.log" 2>&1) || { res "FAIL build"; echo done >> "$REG/results.txt"; exit 1; }
res "build ok ($(cat "$REG/commit" | cut -c1-8))"
S=$(date +%s); ctest --output-on-failure > "$REG/logs/ctest.log" 2>&1; n=$(grep -o "[0-9]* tests failed" "$REG/logs/ctest.log" | head -1)
tail -3 "$REG/logs/ctest.log" | grep -q "100% tests passed" && res "PASS unit tests ($(grep -c 'Passed' "$REG/logs/ctest.log") of them, $(( $(date +%s) - S )) s)" || res "FAIL unit tests ($n) see logs/ctest.log"
run() {   # run NAME [ENV=VALUE ...]   (script tests/NAME.sh)
  local name=$1; shift; local tag="$name"; [ $# -gt 0 ] && tag="$name [$*]"; local log="$REG/logs/$(echo "$tag" | tr ' []=' '____').log"; local t0=$(date +%s)
  if env "$@" timeout 2400 bash "$R/tests/$name.sh" > "$log" 2>&1; then res "PASS $tag ($(( $(date +%s) - t0 )) s)"; else res "FAIL $tag ($(( $(date +%s) - t0 )) s) see $log"; fi
}
for f in "$R"/tests/*_demo.sh; do n=$(basename "$f" .sh); [ -n "$ONLY" ] && ! echo " $ONLY " | grep -q " $n " && continue; run "$n"; done
if [ -z "$ONLY" ] || [ -n "$VARIANTS" ]; then   # (VARIANTS=1: also with ONLY) the same checks with the Llama-style blocks (RoPE, SwiGLU, grouped-query attention)
  run growth_demo ARCH=llama; run growth_demo ARCH=llama KVH=2; run dtrain_demo ARCH=llama KVH=2 STEPS=60
  # v0.7: the mixture of experts (inside the block's shard, and in group shards on other nodes), widening and growing with the Llama-style blocks, the trainer killed at random instants with experts
  run dtrain_demo EXPERTS=4 TOPK=2 ARCH=llama STEPS=60; run dtrain_demo EXPERTS=4 TOPK=2 EXGROUP=2 ARCH=llama KVH=2 STEPS=60; run dtrain_demo EXPERTS=4 TOPK=1 EXGROUP=1 STEPS=60
  run widen_demo ARCH=llama KVH=2; run experts_demo ARCH=llama KVH=2; run kill_demo EXPERTS=4 EXGROUP=2 ARCH=llama STEPS=100 KILLS=6
  # v0.8: experts in group shards - served with and without fan-out, converted into group shards, grown in width, depth and MLP width
  run dtrain_demo EXPERTS=4 TOPK=2 EXGROUP=2 ARCH=llama STEPS=60 SYNCZERO_NO_FANOUT=1
  run widen_demo EXPERTS=4 ARCH=llama "GROWARGS=--expert-group 2"; run widen_demo EXPERTS=4 EXGROUP=2 ARCH=llama "GROWARGS=--widen 2"
  run widen_demo EXPERTS=4 EXGROUP=2 ARCH=llama "GROWARGS=--add-layers 1"; run widen_demo EXPERTS=4 EXGROUP=2 "GROWARGS=--ff 384"
fi
f=$(grep -c "^FAIL" "$REG/results.txt"); p=$(grep -c "^PASS" "$REG/results.txt"); res "SUMMARY: $p passed, $f failed (commit $(cut -c1-8 "$REG/commit"))"; echo done >> "$REG/results.txt"
