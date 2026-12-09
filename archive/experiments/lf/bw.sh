#!/usr/bin/env bash
# bw.sh NAME [-D flags...] -> /var/tmp/lf-94445/w/NAME.wasm  (learned_lin_s3 config: CMakeLists flags + SD_ADAPT=5, lin policy)
N=$1; shift
L=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/learned
cd $L && mkdir -p /var/tmp/lf-94445/w && ../../../../build/toolchain/wasi-sdk/bin/clang++ -std=c++17 -O2 -msimd128 -fno-exceptions -I../../../../runtime/native $(bash tools/flags.sh) -DSD_ADAPT=5 "$@" lin/solution.cpp -mexec-model=reactor -Wl,--initial-memory=67108864 -Wl,--strip-debug -o /var/tmp/lf-94445/w/$N.wasm
