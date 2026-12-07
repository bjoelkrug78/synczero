#!/bin/bash
# Does the project's code give the same bits in WebAssembly? Compiles tests/wasm_spike.cpp (the three start-up self-test fingerprints) for wasm32-wasip1 with the WASI SDK and runs it with Wasmtime;
# the numbers must be the ones `build/test_fmath` prints (arithmetic 7060ff500bfe52c6, Llama blocks be8162ee2cdf8a4a, experts db1ba2d2effe7783) - on every machine, in a browser as well.
#   scripts/wasm-spike.sh /path/to/wasi-sdk-34.0-x86_64-linux /path/to/wasmtime        (both from their GitHub releases: WebAssembly/wasi-sdk, bytecodealliance/wasmtime)
SDK=${1:?the WASI SDK folder}; WT=${2:?the wasmtime binary}; HERE=$(cd "$(dirname "$0")/.." && pwd); OUT=${OUT:-/tmp/synczero_wasm}; mkdir -p "$OUT"
# -DSWARM_FORCE_SCALAR: the portable kernels (no AVX-512 / NEON); the emulation switches give WASI the few POSIX calls the headers mention; -fwasm-exceptions with the standard (exnref) encoding
"$SDK/bin/clang++" --target=wasm32-wasip1 -std=c++20 -O2 -ffp-contract=off -fno-fast-math -DSWARM_FORCE_SCALAR -fwasm-exceptions -mllvm -wasm-use-legacy-eh=false \
  -D_WASI_EMULATED_MMAN -D_WASI_EMULATED_SIGNAL -D_WASI_EMULATED_PROCESS_CLOCKS -I"$HERE/src" "$HERE/tests/wasm_spike.cpp" -o "$OUT/spike.wasm" \
  -lwasi-emulated-mman -lwasi-emulated-signal -lwasi-emulated-process-clocks -lunwind || exit 1
echo "built $OUT/spike.wasm ($(wc -c < "$OUT/spike.wasm") bytes)"; GOT=$("$WT" run -W exceptions=y "$OUT/spike.wasm" | tail -1)
WANT="7060ff500bfe52c6 be8162ee2cdf8a4a db1ba2d2effe7783"; echo "wasm:     $GOT"; echo "expected: $WANT"
[ "$GOT" = "$WANT" ] && echo "PASS: WebAssembly computes the reference arithmetic" || { echo "FAIL"; exit 1; }
