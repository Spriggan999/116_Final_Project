#!/usr/bin/env bash
# Realistic-camera development set for hardening (resumable). 16 scenes x 2 tiers x 2 flights, tiers rotate through
# simulate_hard levels (Ldefault Lfast Lnoisy Lhard Lfaster Lwindy Lextreme) + agile hard / xfast (gyro bias x2.5).
# Feeds: /var/tmp/realism-94445/realdev/feeds/rd-<kind>-<tier>/<flight>.
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
VB=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/viobench
P=/var/tmp/novel-approaches-94445/private; R=/var/tmp/realism-94445; O=$R/realdev
export GEN_OUT_ROOT=$O/eps GEN_SPOOL=$O/spool GEN_CAMERA=real
mkdir -p $O/feeds $GEN_SPOOL
TIERS=(Ldefault Lfast Lnoisy Lhard Lfaster Lwindy Lextreme hard xfast)
declare -A BIAS=([Ldefault]=1.0 [Lfast]=1.0 [Lnoisy]=2.0 [Lhard]=2.0 [Lfaster]=1.0 [Lwindy]=1.0 [Lextreme]=3.0 [hard]=2.5 [xfast]=2.5)
SCENES=()
for h in 140 141 142 143 144 145; do SCENES+=("room ProcTHOR-Train-$h"); done
for s in 221 222 223 224; do SCENES+=("warehouse $R/scenes2/warehouse2-$s-000.glb"); done
for s in 221 222 223 224; do SCENES+=("forest $R/scenes2/forest2-$s-000.glb"); done
for s in 001 002; do SCENES+=("forestig $R/scenes2/forestig-$s-000.glb"); done
feed() { local z=$1 set=$2 n o t; n=$(basename $z .zip); o=$O/feeds/$set/$n; t=$o.tmp; [ -f $o/frames.g8 ] && return
  \rm -rf $t; $VB feed $z -o $t --resolution 320x240 >/dev/null 2>&1 || { echo "feed failed $z"; return; }
  read nf h w c rows < $t/shape.txt
  $PY -c "import numpy as np; a=np.memmap('$t/frames.u8',dtype=np.uint8,mode='r',shape=($nf,$h,$w,$c)); np.ascontiguousarray(a[...,1]).tofile('$t/frames.g8')" && \rm -f $t/frames.u8 && \mv -f $t $o; }
i=0
for entry in "${SCENES[@]}"; do
  kind=${entry%% *}; scene=${entry#* }; stem=$(basename $scene .glb)
  for r in 0 1; do
    tier=${TIERS[$((i % 9))]}; i=$((i+1)); set=rd-$kind-$tier
    [ $(ls $O/feeds/$set 2>/dev/null | grep -v tmp | grep -c "$stem") -ge 2 ] && { echo "skip $set $stem"; continue; }
    echo "=== $(date) $set $stem"
    \rm -rf $O/eps/$set; timeout -k 10 2400 $PY $P/gen_stage3_glb.py $set $tier ${BIAS[$tier]} $((51000 + i)) 2 $scene 2>&1 | grep -E "steps \(|rror"
    for z in $O/eps/$set/*.zip; do [ -f "$z" ] && feed $z $set && \rm -f $z; done
    \rm -rf $GEN_SPOOL/*
  done
done
echo "=== ALL DONE $(date)"
