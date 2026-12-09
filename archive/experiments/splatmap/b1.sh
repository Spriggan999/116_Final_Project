#!/usr/bin/env bash
# batch 1: knob sweep of the existing map flags
cd /var/tmp/realism-94445/splatmap; source /var/tmp/realism-94445/enc/tools/env.sh
MOV="-DMOV_ON=1 -DMOV_DSIG=2.0 -DMOV_T=100 -DMOV_Z0=4.5 -DMOV_V2=1.0"
$PY -I tools/sev.py host_rf_sm_ref --reps 9 14 20 --workers 6 > logs/b1_refB.txt 2>&1
mv res/sm_ref__avg res/sm_refB__avg
$PY -I tools/sev.py host_rf_sm_ref --reps 0 2 5 --workers 6 >> logs/b1_refB.txt 2>&1
for v in "nomap -DMAP=0" "z20 -DMAP_ZMAX=20.0" "t40 -DMAP_T=40.0" "vis10 -DMAP_VIS_MIN=10" "pf2 -DMAP_PF=2" "ncc90 -DMAP_NCC=0.90"; do
  set -- $v; n=sm_$1; shift
  bash bld.sh host $n "$MOV $*" && $PY -I tools/sev.py host_rf_$n --workers 6 > logs/b1_$n.txt 2>&1
done
echo DONE > logs/b1_done.txt
