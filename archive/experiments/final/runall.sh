#!/usr/bin/env bash
# runall.sh MEMBERS... : sims (rr 0-2 x phases 0 7 3 13) + rsel2/rdev2 (rr 0-2 x RF_PHASE 0 50)
source /var/tmp/realism-94445/enc/tools/env.sh; cd /var/tmp/realism-94445/final
for m in "$@"; do for r in 0 1 2; do
  for p in 0 7 3 13; do $PY tools/run.py sf_fin_${m}_r$r ${m}_r${r}_p$p --suite sims --phase $p --workers ${W:-12}; done
  for s in rsel2 rdev2; do for p in 0 50; do $PY tools/run.py sf_fin_${m}_r$r ${m}_r${r}_${s}_p$p --suite $s --phase $p --workers ${W:-12}; done; done
done; done
