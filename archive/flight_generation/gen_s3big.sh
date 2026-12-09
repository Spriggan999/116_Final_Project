#!/usr/bin/env bash
# dev = scene seeds 101-104, test = 105-108 (per kind). Feeds -> /dev/shm/s3/feeds/<set>, zstd copies -> s3store.
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
G=/var/tmp/novel-approaches-94445/private/gen_stage3_glb.py
MF=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/learned/tools/make_feeds.py
export GEN_OUT_ROOT=/dev/shm/s3/episodes GEN_SPOOL=/dev/shm/s3/spool_big
mkdir -p $GEN_SPOOL
i=0
for kind in warehouse forest; do
  for s in 101 102 103 104 105 106 107 108; do
    i=$((i+1)); tier=$([ $((i % 2)) -eq 0 ] && echo xfast || echo hard)
    set=s3-$kind-$([ $s -le 104 ] && echo dev || echo test)
    glb=/var/tmp/vit-94445/s3scenes/$kind-$s-000.glb
    ls -d /var/tmp/vit-94445/s3store/$set/sim-$kind-$s-000-* >/dev/null 2>&1 && continue
    echo "=== $(date) $set $kind $s $tier"
    timeout -k 10 1800 $PY $G $set $tier 2.5 $((42000 + s)) 2 $glb || { echo "=== SKIPPED $s"; continue; }
    $PY $MF /dev/shm/s3/feeds/$set /dev/shm/s3/episodes/$set/*.zip >/dev/null && rm -f /dev/shm/s3/episodes/$set/*.zip
    for d in /dev/shm/s3/feeds/$set/sim-$kind-$s-000-*; do
      o=/var/tmp/vit-94445/s3store/$set/$(basename $d); mkdir -p $o
      cp $d/config.json $d/frame_times.f64 $d/gt.f64 $d/imu.f64 $d/shape.txt $o/ && zstd -q -3 -T8 -f $d/frames.g8 -o $o/frames.g8.zst
    done
    rm -rf $GEN_SPOOL/*
  done
done
echo "=== ALL DONE $(date)"
