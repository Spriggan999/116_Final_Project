#!/usr/bin/env bash
# b2: big-map oracle ceiling (z20 T60) + realistic early-only creation (MD_TC), p0 x DET_RR0 0/1/2
cd /var/tmp/realism-94445/mapdrift; source /var/tmp/realism-94445/enc/tools/env.sh
until [ -f logs/b1_done.txt ]; do sleep 20; done
SETS=$(cat ../accuracy2/sim_sets.txt)
for v in "z20t60 -DMAP_ZMAX=20.0 -DMAP_T=60.0" "or1big -DMD_OR=1 -DMAP_ZMAX=20.0 -DMAP_T=60.0" "tc10 -DMD_TC=10.0" "tc20 -DMD_TC=20.0"; do
  set -- $v; n=$1; shift
  for d in 0 1 2; do bash bld.sh host md_${n}_n$d "$* -DDET_RR0=$d"; done
  MD_GT=1 $PY tools/rep.py $(for d in 0 1 2; do echo host_rf_md_${n}_n$d; done) --phases 0 --sets $SETS --workers 6 > logs/b2_$n.txt 2>&1
  $PY tools/avgm.py ${n}_a3 md_${n}_n0_p0 md_${n}_n1_p0 md_${n}_n2_p0
done
echo DONE > logs/b2_done.txt
