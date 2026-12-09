#!/bin/bash
# extract the kernel region of vins_solver/solution.cpp (own memset/memcpy .. globals) into kern.inc and build kb.wasm
S=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/vins_solver/solution.cpp
a=$(grep -n "^#if MEM_OWN && defined(__wasm_simd128__)" $S | cut -d: -f1); b=$(grep -n "^// ---------------------------------------------------------------- globals" $S | cut -d: -f1)
{ echo "#define MEM_OWN 1"; sed -n "${a},$((b-1))p" $S; } > kern.inc
./kb.sh ${1:-kb.wasm} "${@:2}"
