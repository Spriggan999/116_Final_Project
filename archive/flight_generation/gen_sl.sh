#!/usr/bin/env bash
# evaluation: feeds keep a sparse zero frames.g8; zips kept only for the tilted sets (sandbox). Resumable.
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
VB=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/viobench
P=/var/tmp/novel-approaches-94445/private; R=/var/tmp/realism-94445; O=$R/sl; S=/var/tmp/vit-94445/s3scenes
export GEN_OUT_ROOT=$O/eps GEN_SPOOL=$O/spool
mkdir -p $O/zips $GEN_SPOOL /tmp/learned-94445/feeds
feed() { local z=$1 set=$2 n o t; n=$(basename $z .zip); o=/tmp/learned-94445/feeds/$set/$n; t=$o.tmp; [ -f $o/gt.f64 ] && return
  \rm -rf $t; mkdir -p $(dirname $o); $VB feed $z -o $t --resolution 320x240 >/dev/null 2>&1 || { echo "feed failed $z"; return; }
  read nf h w c rows < $t/shape.txt; \rm -f $t/frames.u8; truncate -s $((nf*h*w)) $t/frames.g8; \mv -f $t $o; }
run() { set=$1 tier=$2 seed=$3 scene=$4 keep=$5
  [ $(ls /tmp/learned-94445/feeds/$set 2>/dev/null | grep -vc tmp) -ge 2 ] && { echo "skip $set"; return; }
  echo "=== $(date) $set $tier $scene dur=${GEN_DUR:-60} mount=${GEN_MOUNT:-default}"
  \rm -rf $O/eps/$set; timeout -k 10 3000 $PY $P/gen_sl.py $set $tier 2.5 $seed 2 $scene 2>&1 | grep -E "steps \(|rror"
  for z in $O/eps/$set/*.zip; do [ -f "$z" ] || continue; feed $z $set
    if [ "$keep" = keep ]; then \mv -f $z $O/zips/$set-$(basename $z); else \rm -f $z; fi; done
  \rm -rf $GEN_SPOOL/* $O/eps/$set; }
run sl-wh-xx xxfast 72001 $S/warehouse-110-000.glb
run sl-fo-xx xxfast 72002 $S/forest-110-000.glb
run sl-room-xx xxfast 72003 ProcTHOR-Train-171
GEN_DUR=120 run sl-wh-120 xfast 72004 $S/warehouse-111-000.glb
GEN_DUR=120 run sl-room-120 xfast 72005 ProcTHOR-Train-172
GEN_MOUNT='{"pose": {"position": [0.08, 0.0, 0.03], "orientation": [0.984807753012208, 0.0, -0.17364817766693033, 0.0]}}' run tl-room-pu20 hard 72006 ProcTHOR-Train-173 keep
GEN_MOUNT='{"pose": {"position": [0.08, 0.02, -0.03], "orientation": [0.9906206073337308, 0.021383453591397386, -0.1313077250403218, -0.03117437381873222]}}' run tl-wh-mix xfast 72007 $S/warehouse-112-000.glb keep
run sl-fo-xx2 xxfast 72008 $S/forest-111-000.glb
GEN_DUR=120 run sl-fo-120 xfast 72009 $S/forest-112-000.glb
run sl-room-xx2 xxfast 72010 ProcTHOR-Train-174
echo "=== ALL DONE $(date)"
