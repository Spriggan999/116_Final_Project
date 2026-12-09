#!/usr/bin/env bash
# tiers alternating hard/xfast. Feeds in /dev/shm/s3/feeds/<set> (RAM), zstd copies in /var/tmp/vit-94445/s3store.
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
G=/var/tmp/novel-approaches-94445/private/gen_stage3.py
MF=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/learned/tools/make_feeds.py
export GEN_OUT_ROOT=/dev/shm/s3/episodes GEN_SPOOL=/dev/shm/s3/spool
one() {   # set house tier
  local set=$1 h=$2 tier=$3
  ls -d /var/tmp/vit-94445/s3store/$set/sim-ProcTHOR-Train-$h-* >/dev/null 2>&1 && return
  echo "=== $(date) $set house $h $tier"
  timeout -k 10 1500 $PY $G $set $tier 2.5 $((31000 + h)) 2 ProcTHOR-Train-$h || { echo "=== SKIPPED $h"; return; }
  $PY $MF /dev/shm/s3/feeds/$set /dev/shm/s3/episodes/$set/*.zip >/dev/null && rm -f /dev/shm/s3/episodes/$set/*.zip
  for d in /dev/shm/s3/feeds/$set/sim-ProcTHOR-Train-$h-*; do
    o=/var/tmp/vit-94445/s3store/$set/$(basename $d); mkdir -p $o
    cp $d/config.json $d/frame_times.f64 $d/gt.f64 $d/imu.f64 $d/shape.txt $o/ && zstd -q -3 -T8 -f $d/frames.g8 -o $o/frames.g8.zst
  done
  rm -rf /dev/shm/s3/spool/*
}
i=0
for h in $(seq 140 151); do i=$((i+1)); one s3-dev $h $([ $((i % 2)) -eq 0 ] && echo xfast || echo hard); done
for h in $(seq 152 163) 188 189 190 191; do i=$((i+1)); one s3-test $h $([ $((i % 2)) -eq 0 ] && echo xfast || echo hard); done
echo "=== ALL DONE $(date)"
