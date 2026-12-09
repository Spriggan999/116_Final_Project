#!/bin/bash
# kb.sh OUT.wasm [-D...]: kernel bench module
T=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/build/toolchain/wasi-sdk/bin
out=$1; shift
$T/clang++ -O3 -msimd128 -fno-exceptions -mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mno-bulk-memory -mno-bulk-memory-opt -mexec-model=reactor "$@" kb.cpp -o $out
