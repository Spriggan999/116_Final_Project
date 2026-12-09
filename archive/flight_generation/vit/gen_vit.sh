#!/usr/bin/env bash
# Extra training flights for 7_testing_vit: ProcTHOR houses unused by our splits, 3 agile no-hover flights each (gyro bias x2.5),
# tiers rotating med/hard/xfast/xxfast; zips in /dev/shm, converted to compact 120x160 feeds, zips deleted.
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
G=/var/tmp/novel-approaches-94445/private/gen_agile2.py
CF=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/7_testing_vit/tools/compact_feed.py
export GEN_OUT_ROOT=/dev/shm/vit-94445/episodes GEN_SPOOL=/dev/shm/vit-94445/spool VIOBENCH_SPOOL=/dev/shm/vit-94445/spool
TIERS=(med hard xfast xxfast)
for h in $(seq 2 59) 96 97 98 99 $(seq 131 163) 188 189 190 191; do
  ls -d /dev/shm/vit-94445/feeds/gen-agile/sim-ProcTHOR-Train-$h-* >/dev/null 2>&1 && continue
  tier=${TIERS[$((h % 4))]}
  echo "=== $(date) house $h $tier"
  timeout -k 10 1200 $PY $G gen-agile $tier 2.5 $((20000 + h)) 3 ProcTHOR-Train-$h || echo "=== SKIPPED $h"
  ls /dev/shm/vit-94445/episodes/gen-agile/*.zip >/dev/null 2>&1 && $PY $CF /dev/shm/vit-94445/feeds/gen-agile /dev/shm/vit-94445/episodes/gen-agile/*.zip >/dev/null && rm -f /dev/shm/vit-94445/episodes/gen-agile/*.zip
  rm -rf /dev/shm/vit-94445/spool/*
done
echo "=== ALL DONE $(date)"
