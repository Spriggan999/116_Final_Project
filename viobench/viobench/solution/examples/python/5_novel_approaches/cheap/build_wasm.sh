#!/usr/bin/env bash
# build_wasm.sh OUT.wasm [-DFLAG=..]   (wasi-sdk toolchain, -O3, no bulk memory so the output is 7 SIMD stores)
set -e
cd "$(dirname "$0")"
out=$1; shift
WS=../../../..
$WS/build/toolchain/wasi-sdk/bin/clang++ -O3 -msimd128 -mno-bulk-memory -mno-bulk-memory-opt -fno-exceptions \
    -I$WS/runtime/native "$@" solution.cpp -mexec-model=reactor -o "$out"
