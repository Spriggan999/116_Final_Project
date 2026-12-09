#!/usr/bin/env bash
# v2 (realistic) warehouse/forest scenes 211-214, 2 flights each, flown twice: blur-only camera (set *-b) and realistic camera (*-c).
# Scenes are regenerated from their seed into /dev/shm; zips -> 320x240 green feeds in /dev/shm/s3/feeds/<set>.
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
VB=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/viobench
P=/var/tmp/novel-approaches-94445/private
export GEN_OUT_ROOT=/dev/shm/s3/eps GEN_SPOOL=/dev/shm/s3/spool_real
mkdir -p $GEN_SPOOL /dev/shm/s3scenes2 /dev/shm/s3/keepzips
feed() {   # zip set
  local z=$1 set=$2 n o t
  n=$(basename $1 .zip); o=/dev/shm/s3/feeds/$set/$n; t=$o.tmp
  [ -f $o/frames.g8 ] && return
  rm -rf $t; $VB feed $z -o $t --resolution 320x240 >/dev/null 2>&1 || { echo "feed failed $z"; return; }
  read nf h w c rows < $t/shape.txt
  $PY -c "import numpy as np; a=np.memmap('$t/frames.u8',dtype=np.uint8,mode='r',shape=($nf,$h,$w,$c)); np.ascontiguousarray(a[...,1]).tofile('$t/frames.g8')" && rm -f $t/frames.u8 && mv -f $t $o
}
i=0
for k in warehouse forest; do for s in 211 212 213 214; do
  i=$((i+1)); tier=$([ $((i%2)) -eq 0 ] && echo xfast || echo hard)
  g=/dev/shm/s3scenes2/${k}2-$s-000.glb
  [ -f $g ] || $PY $P/scenegen2.py /dev/shm/s3scenes2 --kind $k --count 1 --seed $s | cut -c1-220
  for cam in b c; do
    set=real-$k-$cam
    echo "=== $(date) $set $g $tier"
    GEN_CAMERA=$([ $cam = c ] && echo real || echo blur) timeout -k 10 1800 $PY $P/gen_stage3_glb.py $set $tier 2.5 $((48000+s)) 2 $g 2>&1 | grep -E "steps \(|rror"
    for z in /dev/shm/s3/eps/$set/*.zip; do [ -f "$z" ] || continue; feed $z $set; if [ $s = 211 ]; then mv -f $z /dev/shm/s3/keepzips/; else rm -f $z; fi; done
    rm -rf $GEN_SPOOL/*
  done
done; done
echo "=== ALL DONE $(date)"
