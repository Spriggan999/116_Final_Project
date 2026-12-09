#!/usr/bin/env bash
# bw.sh NAME SRC.cpp [-D...] : /var/tmp/realism-94445/goats/w/NAME.wasm
set -e; n=$1; src=$2; shift 2
/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/build/toolchain/wasi-sdk/bin/clang++ -O3 -msimd128 -fno-exceptions -I/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/runtime/native "$@" /var/tmp/realism-94445/goats/src/$src -mexec-model=reactor -Wl,--initial-memory=67108864 -o /var/tmp/realism-94445/goats/w/$n.wasm
