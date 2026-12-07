#!/bin/bash
# Builds the browser's training core (web/helper_core.cpp) with the WASI SDK, and checks it against the native build.
#   scripts/build-helper-wasm.sh /path/to/wasi-sdk-34.0-x86_64-linux /path/to/wasmtime      (GitHub: WebAssembly/wasi-sdk, bytecodealliance/wasmtime)
# Produces web/helper.wasm (what the browser loads: a WASI reactor, legacy exception encoding - the one every browser has) and runs a self-test build of the same source in Wasmtime (standard exnref encoding) and natively:
# the fingerprints of a fixed training round must be identical.
SDK=${1:?the WASI SDK folder}; WT=${2:?the wasmtime binary}; HERE=$(cd "$(dirname "$0")/.." && pwd); OUT=${OUT:-/tmp/synczero_wasm}; mkdir -p "$OUT"
COMMON="-std=c++20 -O2 -ffp-contract=off -fno-fast-math -DSWARM_FORCE_SCALAR -DSWARM_NO_NET -D_WASI_EMULATED_MMAN -D_WASI_EMULATED_SIGNAL -D_WASI_EMULATED_PROCESS_CLOCKS -I$HERE/src"
LIBS="-lwasi-emulated-mman -lwasi-emulated-signal -lwasi-emulated-process-clocks -lunwind"
"$SDK/bin/clang++" --target=wasm32-wasip1 $COMMON -fwasm-exceptions -mexec-model=reactor "$HERE/web/helper_core.cpp" -o "$HERE/web/helper.wasm" $LIBS || exit 1
echo "built web/helper.wasm ($(wc -c < "$HERE/web/helper.wasm") bytes)"
"$SDK/bin/clang++" --target=wasm32-wasip1 $COMMON -DHC_SELFTEST -fwasm-exceptions -mllvm -wasm-use-legacy-eh=false "$HERE/web/helper_core.cpp" -o "$OUT/selftest.wasm" $LIBS || exit 1
WASM=$("$WT" run -W exceptions=y "$OUT/selftest.wasm" | tail -1)
clang++ $COMMON -DHC_SELFTEST "$HERE/web/helper_core.cpp" -o "$OUT/selftest_native" -pthread || exit 1
NATIVE=$("$OUT/selftest_native" | tail -1); echo "wasm:   $WASM"; echo "native: $NATIVE"
[ "$WASM" = "$NATIVE" ] && echo "PASS: the browser's core computes the native bits" || { echo "FAIL"; exit 1; }
