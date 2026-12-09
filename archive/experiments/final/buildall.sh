#!/usr/bin/env bash
cd /var/tmp/realism-94445/final
declare -A M=( [m0]="" [m1]="-DMAX_FEATS=40" [m2]="-DSIG_PX=0.8" [m3]="-DWIN=13" [m4]="-DDPF_Z0=2.6"
  [n5]="" [n6]="-DSIG_PX=0.9" [n7]="-DDPF_Z0=1.8" [n8]="-DWIN=13" [n9]="-DMAX_FEATS=40" [n10]="-DSIG_PX=0.8" [n11]="-DDPF_Z0=2.6" )
declare -A OFF=( [n5]=24 [n8]=24 [n9]=24 [n10]=24 [n11]=24 )
for m in "${!M[@]}"; do for r in 0 1 2; do
  [ -x /tmp/learned-94445/bin/sf_fin_${m}_r$r ] && continue
  ./bm.sh ${m}_r$r "${M[$m]}" "-DDET_RR0=$((r + ${OFF[$m]:-0}))" &
  while [ $(jobs -r | wc -l) -ge 8 ]; do sleep 1; done
done; done; wait; echo BUILT
