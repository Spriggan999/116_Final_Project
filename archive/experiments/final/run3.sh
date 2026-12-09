#!/usr/bin/env bash
# resumable: Dt3+k1 vs D+k1 e4 members, DET_RR0 0, sims phases 0 7 3 13 + rsel2/rdev2 p0
source /var/tmp/realism-94445/enc/tools/env.sh; cd /var/tmp/realism-94445/final
find /tmp/fin-94445/traj -name '*.part.npy' -delete; rm -f /tmp/fin-94445/tmp-*
for m in k1 k2 k3 k4 t1 t2 t3 t4; do
  for p in 0 7 3 13; do $PY tools/run.py sf_fin_${m}_r0 ${m}_r0_p$p --suite sims --phase $p --workers 15; done
  for s in rsel2 rdev2; do $PY tools/run.py sf_fin_${m}_r0 ${m}_r0_${s}_p0 --suite $s --phase 0 --workers 15; done
done >> logs/run3.txt 2>&1
$PY tools/validate.py > logs/validate3.txt 2>&1; echo ALLDONE3 >> logs/run3.txt
