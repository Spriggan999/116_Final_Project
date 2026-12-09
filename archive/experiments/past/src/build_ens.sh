#!/usr/bin/env bash
# build_ens.sh host|wasm NAME "FLAGS member 0" "FLAGS member 1" ...
#   host -> /tmp/learned-<uid>/bin/host_vreal_NAME (bit-identical host replay); wasm -> ./NAME.wasm
# Every member gets build_host.sh's x155 pipeline flags plus its own; see make_ens.py.
set -e
cd "$(dirname "$0")"
kind=$1; name=$2; shift 2
gen=/tmp/past-$(id -u)-gen; mkdir -p $gen
python3 make_ens.py $gen/$name.cpp "$@"
if [ "$kind" = host ]; then
  g++ -O2 -std=c++17 -ffp-contract=off -D__wasm_simd128__ -D__wasm_bulk_memory__ -Ihostsimd -I. -I/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/../../../runtime/native \
      $gen/$name.cpp ${HOSTRUN:-/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/learned/tools/host_run.cpp} -o /tmp/learned-$(id -u)/bin/host_past_$name
else
  WS=${WS:-/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/../../..}
  CLANG=${CLANG:-$WS/build/toolchain/wasi-sdk/bin/clang++}
  $CLANG -O3 -msimd128 -fno-exceptions -mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mno-bulk-memory -mno-bulk-memory-opt \
      -I. -I$WS/runtime/native $gen/$name.cpp -mexec-model=reactor -Wl,--initial-memory=67108864 -o $name.wasm
fi
