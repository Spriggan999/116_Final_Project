#!/usr/bin/env bash
# b1: oracle decomposition (p0, DET_RR0 0/1/2) vs base
cd /var/tmp/realism-94445/mapdrift; source /var/tmp/realism-94445/enc/tools/env.sh
SETS=$(cat ../accuracy2/sim_sets.txt)
for v in "base " "or1 -DMD_OR=1" "or2 -DMD_OR=2" "or3 -DMD_OR=3" "or4a -DMD_OR=4 -DMD_T0=2.0" "or4b -DMD_OR=4 -DMD_T0=6.0"; do
  set -- $v; n=$1; shift
  for d in 0 1 2; do bash bld.sh host md_${n}_n$d "$* -DDET_RR0=$d"; done
  MD_GT=1 $PY tools/rep.py $(for d in 0 1 2; do echo host_rf_md_${n}_n$d; done) --phases 0 --sets $SETS --workers 10 > logs/b1_$n.txt 2>&1
  $PY tools/avgm.py ${n}_a3 md_${n}_n0_p0 md_${n}_n1_p0 md_${n}_n2_p0
done
echo DONE > logs/b1_done.txt
