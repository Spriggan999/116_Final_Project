#!/usr/bin/env bash
# build_ens.sh host|wasm NAME "FLAGS member 0" "FLAGS member 1" ...
#   host -> /tmp/learned-<uid>/bin/host_lle_NAME (host replay, same outputs as the wasm); wasm -> ./NAME.wasm
# Every member = learned_lin_s3_rb configuration + its own flags; see make_ens.py.
set -e
cd "$(dirname "$0")"
kind=$1; name=$2; shift 2
gen=/tmp/lle-$(id -u)-gen; mkdir -p $gen
python3 make_ens.py $gen/$name.cpp "$@"
if [ "$kind" = host ]; then
  mkdir -p /tmp/learned-$(id -u)/bin
  g++ -O2 -std=c++17 -ffp-contract=off -I. -I../../../../runtime/native $gen/$name.cpp tools/host_run.cpp \
      -o /tmp/learned-$(id -u)/bin/host_lle_$name
else
  WS=${WS:-../../../..}
  CLANG=${CLANG:-$WS/build/toolchain/wasi-sdk/bin/clang++}
  $CLANG -std=c++17 -O2 -msimd128 -fno-exceptions -I. -I$WS/runtime/native $gen/$name.cpp -mexec-model=reactor \
      -Wl,--initial-memory=67108864 -Wl,--strip-debug -o $name.wasm
fi
