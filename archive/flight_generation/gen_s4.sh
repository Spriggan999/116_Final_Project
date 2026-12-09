#!/usr/bin/env bash
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
VB=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/viobench
P=/var/tmp/novel-approaches-94445/private; R=/var/tmp/realism-94445; O=$R/s4
export GEN_OUT_ROOT=$O/eps GEN_SPOOL=$O/spool
mkdir -p $O/feeds $GEN_SPOOL
feed() { local z=$1 set=$2 n o t; n=$(basename $z .zip); o=$O/feeds/$set/$n; t=$o.tmp; [ -f $o/frames.g8 ] && return
  \rm -rf $t; $VB feed $z -o $t --resolution 320x240 >/dev/null 2>&1 || { echo "feed failed $z"; return; }
  read nf h w c rows < $t/shape.txt
  $PY -c "import numpy as np; a=np.memmap('$t/frames.u8',dtype=np.uint8,mode='r',shape=($nf,$h,$w,$c)); np.ascontiguousarray(a[...,1]).tofile('$t/frames.g8')" && \rm -f $t/frames.u8 && \mv -f $t $o; }
i=0
for k in warehouse forest; do for s in 241 242 243 244; do
  i=$((i+1)); tier=$([ $((i%2)) -eq 0 ] && echo xfast || echo hard); set=s4-$k; stem=${k}4-$s-000
  [ $(ls $O/feeds/$set 2>/dev/null | grep -v tmp | grep -c "$stem") -ge 2 ] && { echo "skip $stem"; continue; }
  echo "=== $(date) $set $stem $tier"
  \rm -rf $O/eps/$set; timeout -k 10 2400 $PY $P/gen_stage3_glb.py $set $tier 2.5 $((81000 + s)) 2 $R/scenes4/$stem.glb 2>&1 | grep -E "steps \(|rror"
  for z in $O/eps/$set/*.zip; do [ -f "$z" ] && feed $z $set && \rm -f $z; done
  \rm -rf $GEN_SPOOL/*
done; done
echo "=== ALL DONE $(date)"
