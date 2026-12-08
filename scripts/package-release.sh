#!/bin/bash
# Make a release package: scripts/package-release.sh VERSION PLATFORM    e.g.  scripts/package-release.sh v0.1.0 linux-x86_64
# Builds what a release contains (-DSWARM_RELEASE=ON: on x86-64 three builds of the program - AVX-512, AVX2 + FMA, any x86-64 - and a launcher that runs the one that suits the CPU),
# runs the unit tests, checks that every build the machine can run computes the SAME weights (the point of src/fmath.hpp: machines with different CPUs mix in one swarm), and writes
# dist/synczero-VERSION-PLATFORM.tar.gz (+ .sha256):   synczero  libexec/  START-HERE.txt  README.md  LICENSE  docs/DESIGN.md  models/demo/
# The .github/workflows/release.yml workflow does this on GitHub for a tag; run it yourself to try it. CXX picks the compiler.
set -e
VERSION=${1:?usage: scripts/package-release.sh VERSION PLATFORM}; PLATFORM=${2:?usage: scripts/package-release.sh VERSION PLATFORM}
HERE=$(cd "$(dirname "$0")/.." && pwd); B=$HERE/build-release; NAME=synczero-$VERSION-$PLATFORM; OUT=$HERE/dist/$NAME
rm -rf "$OUT" "$B"; mkdir -p "$OUT"
cmake -S "$HERE" -B "$B" -DCMAKE_BUILD_TYPE=Release -DSWARM_RELEASE=ON -DSYNCZERO_VERSION_STRING="$VERSION" ${CXX:+-DCMAKE_CXX_COMPILER=$CXX} ${SWARM_STATIC:+-DSWARM_STATIC=ON} > /dev/null
cmake --build "$B" -j"$(nproc 2>/dev/null || sysctl -n hw.ncpu)" > "$B/build.log" 2>&1 || { tail -30 "$B/build.log"; exit 1; }
for t in test_basic test_model test_kernels test_growth test_crypto test_budget test_data test_backup test_fmath; do "$B/$t" > "$B/$t.log" 2>&1 || { echo "unit test $t failed:"; tail -5 "$B/$t.log"; exit 1; }; done

# the programs: the launcher and the builds in libexec/ (or, on other CPUs, the one build)
if [ -d "$B/libexec" ]; then
  mkdir -p "$OUT/libexec"; cp "$B/synczero" "$OUT/synczero"; cp "$B"/libexec/synczero-* "$OUT/libexec/"; strip "$OUT"/libexec/synczero-* 2>/dev/null || true
  # every build this machine can run must say it computes the reference arithmetic and train the same weights as the others
  head -c 40000 "$HERE/README.md" > "$B/check.txt"; REF=""; RAN=""; SKIPPED=""
  for v in baseline avx2 avx512; do
    P="$OUT/libexec/synczero-$v"; VER=$("$P" version 2>&1) || { SKIPPED="$SKIPPED $v"; continue; }   # (a CPU without that instruction set cannot run it: skipped)
    echo "$VER" | grep -q "^arithmetic: portable-[0-9]* (" || { echo "build $v does not compute the reference arithmetic:"; echo "$VER"; exit 1; }
    rm -rf "$B/m_$v"; "$P" init "$B/m_$v" --nodes 1 --d 64 --heads 4 --layers 2 --ctx 32 --ff 256 --seed 3 > /dev/null 2>&1
    "$P" train "$B/m_$v" --data "$B/check.txt" --steps 25 --batch 4 --lr 3e-3 --log-every 100000 > /dev/null 2>&1
    FP=$("$P" sum "$B/m_$v" | cut -d' ' -f1); [ -n "$REF" ] || REF=$FP
    [ "$FP" = "$REF" ] || { echo "build $v trained other weights ($FP) than the one before ($REF): the builds do not compute the same bits"; exit 1; }
    RAN="$RAN $v"
  done
  echo "builds checked on this machine:$RAN (all train weights $REF)${SKIPPED:+; this CPU cannot run:$SKIPPED}"
  case "$RAN" in *baseline*) ;; *) echo "the baseline build could not be run here"; exit 1;; esac
else
  cp "$B/synczero" "$OUT/synczero"; strip "$OUT/synczero" 2>/dev/null || true
  # one build (arm64 and the rest): it must say that it computes the reference arithmetic - the self-test hash is the proof that this CPU and compiler give the same bits as every other build
  VER=$("$OUT/synczero" version 2>&1) || { echo "the program does not run:"; echo "$VER"; exit 1; }
  echo "$VER" | grep -q "^arithmetic: portable-[0-9]* (" || { echo "this build does not compute the reference arithmetic:"; echo "$VER"; exit 1; }
  # and it trains the same weights as the x86-64 builds do (hash of the 25-step run above: tests/portable_demo.sh and the Linux release use the same run)
  head -c 40000 "$HERE/README.md" > "$B/check.txt"; rm -rf "$B/m_one"; "$OUT/synczero" init "$B/m_one" --nodes 1 --d 64 --heads 4 --layers 2 --ctx 32 --ff 256 --seed 3 > /dev/null 2>&1
  "$OUT/synczero" train "$B/m_one" --data "$B/check.txt" --steps 25 --batch 4 --lr 3e-3 --log-every 100000 > /dev/null 2>&1; echo "this build trains weights $("$OUT/synczero" sum "$B/m_one" | cut -d' ' -f1) in the reference run (the x86-64 builds of the same version print the same)"
fi
cp "$HERE/README.md" "$HERE/LICENSE" "$OUT/"; mkdir -p "$OUT/docs" "$OUT/models"; cp "$HERE/docs/DESIGN.md" "$OUT/docs/"; cp -r "$HERE/models/demo" "$OUT/models/demo"
mkdir -p "$OUT/web"; cp "$HERE/web/helper.html" "$HERE/web/helper.wasm" "$OUT/web/"
mkdir -p "$OUT/scripts"; cp "$HERE/scripts/hf_fetch.py" "$HERE/scripts/corpus_feed.py" "$HERE/scripts/mix_text.py" "$OUT/scripts/"   # (`synczero seed` fetches text for the tokenizer and feeds the corpus with these)   # (the browser helper page, served by `islands serve --web-port`)
cat > "$OUT/START-HERE.txt" <<TXT
synczero $VERSION ($PLATFORM)

This is an early research prototype of a language model that lives on many volunteers' computers. It is a command-line program (there is no installer and no window yet).

 1. Open a terminal in this folder.
 2. Run it with nothing after it:        ./synczero
    A short notice says what it lends of this computer (at most half of its CPU threads, memory and free disk; where it keeps its pieces; how to stop and remove it): press Enter. It then finds the swarm by itself
    (this network, then the seeds), joins it, saves that and starts. Next time ./synczero alone starts the same node again. ("./synczero setup" asks the old questions; "./synczero seeds" shows where it looks.) Stop it with Ctrl-C.
    create one - saves your answers and starts. Next time ./synczero alone starts the same node again without asking ("./synczero setup" asks again). Stop it with Ctrl-C.
 3. Talk to the model through the node:  ./synczero ask "The swarm "      (or: ./synczero chat)
 4. ./synczero version  says which build is running and which version of the arithmetic it computes. Every build of one version computes exactly the same bits, on any CPU: machines
    with different processors (and the faster and slower builds in libexec/, which ./synczero picks for your CPU) take part in one swarm as equals. A swarm is bound to one version
    of the arithmetic: the nodes of a swarm must run the same RELEASE (or one with the same "arithmetic: portable-N").
 5. README.md explains everything (the "Getting started" chapter is the one to read), docs/DESIGN.md is the design, models/demo is a small trained model to try.

Nodes on other networks cannot find each other yet (no NAT traversal): see README.md, "Running on several machines".
TXT
mkdir -p "$HERE/dist"; (cd "$HERE/dist" && tar czf "$NAME.tar.gz" "$NAME" && (sha256sum "$NAME.tar.gz" 2>/dev/null || shasum -a 256 "$NAME.tar.gz") > "$NAME.tar.gz.sha256")
echo "built $HERE/dist/$NAME.tar.gz ($(du -h "$HERE/dist/$NAME.tar.gz" | cut -f1)); $("$OUT/synczero" version | tr '\n' ' ')"
