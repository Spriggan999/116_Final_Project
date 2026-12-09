#!/usr/bin/env bash
# 320-vs-640 comparison flights: ProcTHOR 20-25 (rooms) and procedural warehouse/forest seeds 110-113, 2 flights each.
# Each zip -> green feeds at 320x240 and 640x480 (/dev/shm/s3/feeds/<set>-r320|-r640); zips of the first scene of each kind kept for fuel.
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
VB=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/viobench
G=/var/tmp/novel-approaches-94445/private/gen_stage3_glb.py
export GEN_OUT_ROOT=/dev/shm/s3/eps GEN_SPOOL=/dev/shm/s3/spool_res
mkdir -p $GEN_SPOOL /dev/shm/s3/keepzips
feeds() {   # zip set
  local z=$1 set=$2 n=$(basename $1 .zip)
  for r in 320x240 640x480; do
    local tag=r${r%%x*} o=/dev/shm/s3/feeds/$set-$tag/$n t=/dev/shm/s3/feeds/$set-$tag/$n.tmp
    [ -f $o/frames.g8 ] && continue
    rm -rf $t; $VB feed $z -o $t --resolution $r >/dev/null 2>&1 || { echo "feed failed $z $r"; continue; }
    read nf h w c rows < $t/shape.txt
    $PY -c "import numpy as np,sys; a=np.memmap('$t/frames.u8',dtype=np.uint8,mode='r',shape=($nf,$h,$w,$c)); np.ascontiguousarray(a[...,1]).tofile('$t/frames.g8')" && rm -f $t/frames.u8 && mv $t $o
  done
}
i=0
run() { set=$1 tier=$2 seed=$3 scene=$4 keep=$5
  echo "=== $(date) $set $scene $tier"
  timeout -k 10 1800 $PY $G $set $tier 2.5 $seed 2 $scene 2>&1 | grep -E "steps \(|rror"
  for z in /dev/shm/s3/eps/$set/*.zip; do [ -f "$z" ] || continue; feeds $z $set; if [ "$keep" = 1 ]; then mv $z /dev/shm/s3/keepzips/; else rm -f $z; fi; done
  rm -rf $GEN_SPOOL/*
}
for h in 20 21 22 23 24 25; do i=$((i+1)); run res-room $([ $((i%2)) -eq 0 ] && echo xfast || echo hard) $((47000+h)) ProcTHOR-Train-$h $([ $h = 20 ] && echo 1 || echo 0); done
for k in warehouse forest; do for s in 110 111 112 113; do i=$((i+1)); run res-$k $([ $((i%2)) -eq 0 ] && echo xfast || echo hard) $((47100+s)) /var/tmp/vit-94445/s3scenes/$k-$s-000.glb $([ $s = 110 ] && echo 1 || echo 0); done; done
echo "=== ALL DONE $(date)"
