#!/usr/bin/env bash
# /tmp/learned-94445/feeds/yaw-{dev,test}), zstd copies of frames in learnprior/yawstore. Resumable.
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
VB=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/viobench
P=/var/tmp/novel-approaches-94445/private; L=/var/tmp/realism-94445/learnprior; S=/dev/shm/learnprior-94445
mkdir -p $S/eps $S/spool $S/feeds $L/yawstore $L/scenesR
export GEN_OUT_ROOT=$S/eps GEN_SPOOL=$S/spool
feed() { local z=$1 set=$2 n o t; n=$(basename $z .zip); o=$S/feeds/$set/$n; t=$o.tmp; [ -f $o/frames.g8 ] && return
  rm -rf $t; $VB feed $z -o $t --resolution 320x240 >/dev/null 2>&1 || { echo "feed failed $z"; return; }
  read nf h w c rows < $t/shape.txt
  $PY -c "import numpy as np; a=np.memmap('$t/frames.u8',dtype=np.uint8,mode='r',shape=($nf,$h,$w,$c)); np.ascontiguousarray(a[...,1]).tofile('$t/frames.g8')" && rm -f $t/frames.u8 && mv -f $t $o
  local st=$L/yawstore/$set/$n; mkdir -p $st; cp $o/config.json $o/frame_times.f64 $o/gt.f64 $o/imu.f64 $o/shape.txt $st/ && zstd -q -10 -T4 -f $o/frames.g8 -o $st/frames.g8.zst; }
one() {  # set scene tier yaw seed
  local set=$1 sc=$2 tier=$3 yw=$4 seed=$5 ex=$6 stem=$(basename $2 .glb)
  [ $(ls $L/yawstore/$set 2>/dev/null | grep -c -- "$stem-") -ge 2 ] && { echo "skip $set $stem"; return; }
  echo "=== $(date +%T) $set $stem $tier yaw $yw"
  rm -rf $S/eps/$set; GEN_EXTRA="$ex" IG_YAW="$yw" timeout -k 10 2400 $PY $L/gen_render_yaw.py $set $tier 2.5 $seed 2 $sc 2>&1 | grep -E "steps \(|rror"
  for z in $S/eps/$set/*.zip; do [ -f "$z" ] && feed $z $set && rm -f $z; done
  rm -rf $S/spool/*
}
glb() { local s=$1 k v; k=$([ $((s%2)) -eq 0 ] && echo warehouse || echo forest); v=$([ $(((s/2)%2)) -eq 0 ] && echo "" || echo 2)
  local f=$L/scenesR/$k$v-$s-000.glb; [ -f $f ] || $PY $P/scenegen$v.py $L/scenesR --kind $k --count 1 --seed $s >/dev/null 2>&1; echo $f; }
one yaw-dev ProcTHOR-Train-96 xfast "3.14159,0" 61096
one yaw-dev ProcTHOR-Train-97 hard "0,0.4" 61097
one yaw-dev $(glb 3500) xfast "3.14159,0" 61500 "CONNECTION_DISTANCE=12.0"
one yaw-dev $(glb 3501) xfast "3.14159,0" 61501 "CONNECTION_DISTANCE=12.0"
one yaw-test ProcTHOR-Train-131 xfast "3.14159,0" 61131
one yaw-test ProcTHOR-Train-132 hard "0,0.4" 61132
one yaw-test ProcTHOR-Train-133 xfast "1.5708,0" 61133 "CONNECTION_DISTANCE=8.0"
one yaw-test $(glb 3700) xfast "3.14159,0" 61700 "CONNECTION_DISTANCE=12.0"
one yaw-test $(glb 3701) xfast "3.14159,0" 61701 "CONNECTION_DISTANCE=12.0"
one yaw-test $(glb 3702) x3fast "3.14159,0.2" 61702 "CONNECTION_DISTANCE=12.0;ROADMAP_SPACING=3.0"
one yaw-dev ProcTHOR-Train-98 xfast "1.5708,0" 61098 "CONNECTION_DISTANCE=8.0"
one yaw-dev ProcTHOR-Train-99 xfast "3.14159,0" 61099
one yaw-dev $(glb 3502) hard "0,0.4" 61502 "CONNECTION_DISTANCE=12.0"
one yaw-dev $(glb 3503) x3fast "3.14159,0.2" 61503 "CONNECTION_DISTANCE=12.0;ROADMAP_SPACING=3.0"
one yaw-test ProcTHOR-Train-134 xfast "3.14159,0" 61134
one yaw-test $(glb 3703) hard "0,0.4" 61703 "CONNECTION_DISTANCE=12.0"
rm -f $L/scenesR/*.glb
echo "=== RENDER DONE $(date)"
