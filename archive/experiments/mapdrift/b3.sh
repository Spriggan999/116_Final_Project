#!/usr/bin/env bash
cd /var/tmp/realism-94445/mapdrift; source /var/tmp/realism-94445/enc/tools/env.sh
SETS=$(cat ../accuracy2/sim_sets.txt)
for v in "or4big2 -DMD_OR=4 -DMD_T0=2.0 -DMAP_ZMAX=20.0 -DMAP_T=60.0" "or4big6 -DMD_OR=4 -DMD_T0=6.0 -DMAP_ZMAX=20.0 -DMAP_T=60.0"; do
  set -- $v; n=$1; shift
  for d in 0 1 2; do bash bld.sh host md_${n}_n$d "$* -DDET_RR0=$d"; done
  MD_GT=1 $PY tools/rep.py $(for d in 0 1 2; do echo host_rf_md_${n}_n$d; done) --phases 0 --sets $SETS --workers 6 > logs/b3_$n.txt 2>&1
  $PY tools/avgm.py ${n}_a3 md_${n}_n0_p0 md_${n}_n1_p0 md_${n}_n2_p0
done
echo DONE > logs/b3_done.txt
