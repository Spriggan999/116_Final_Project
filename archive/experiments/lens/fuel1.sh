#!/usr/bin/env bash
# fuel1.sh NAME... : single-member wasm (K=1 wrapper) + fuelprof on 6 s3 feeds -> fp/NAME.txt (skip if done)
E=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/learned_ens
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
FEEDS="$(ls -d /tmp/learned-94445/feeds/s3-dev/* | head -2) $(ls -d /tmp/learned-94445/feeds/s3-warehouse-dev/* | head -2) $(ls -d /tmp/learned-94445/feeds/s3-forest-dev/* | head -2)"
for n in "$@"; do
  [ -s fp/$n.txt ] && { echo "$n $(tail -1 fp/$n.txt)"; continue; }
  f=$(cat est/$n/flags.txt 2>/dev/null)
  (cd $E && python3 make_ens.py /tmp/lle-94445-gen-$n.cpp "$f" && ../../../../build/toolchain/wasi-sdk/bin/clang++ -std=c++17 -O2 -msimd128 -fno-exceptions -I. -I../../../../runtime/native /tmp/lle-94445-gen-$n.cpp -mexec-model=reactor -Wl,--initial-memory=67108864 -Wl,--strip-debug -o /var/tmp/lens-94445/w/$n.wasm 2>/dev/null)
  $PY /var/tmp/lf-94445/fuelprof.py w/$n.wasm $FEEDS > fp/$n.tmp 2>&1 && \mv -f fp/$n.tmp fp/$n.txt
  echo "$n $(tail -1 fp/$n.txt)"
done
