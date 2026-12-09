#!/usr/bin/env bash
# build.sh OUT.wasm SRC.cpp [flags]   wasm build with the fuel-tuned flags of vins_real/build_wasm.sh (+ relaxed SIMD unless NORELAX=1)
set -e
S=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution
CLANG=${CLANG:-$S/build/toolchain/wasi-sdk/bin/clang++}
out=$1; src=$2; shift 2
RELAX="-mrelaxed-simd"; [ -n "$NORELAX" ] && RELAX=""
$CLANG -O3 -std=c++17 -msimd128 $RELAX -fno-exceptions -mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mno-bulk-memory -mno-bulk-memory-opt \
    -I$S/runtime/native -I"$(dirname "$0")" "$@" "$src" -mexec-model=reactor -Wl,--initial-memory=67108864 -o "$out"
