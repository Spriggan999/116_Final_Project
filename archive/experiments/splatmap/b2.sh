#!/usr/bin/env bash
# batch 2: splat flags (SM_*) on the sims, 3 replicates
cd /var/tmp/realism-94445/splatmap; source /var/tmp/realism-94445/enc/tools/env.sh
until [ -f logs/b1_done.txt ]; do sleep 20; done
MOV="-DMOV_ON=1 -DMOV_DSIG=2.0 -DMOV_T=100 -DMOV_Z0=4.5 -DMOV_V2=1.0"
for v in "wf -DSM_COV=1 -DSM_WF=1" "wf3 -DSM_COV=1 -DSM_WF=1 -DSM_RINF=3.0" "win -DSM_COV=1 -DSM_WIN=1 -DSM_DK=0.01" "win6 -DSM_COV=1 -DSM_WIN=1 -DSM_DK=0.005 -DSM_K=2.5" \
         "mg10 -DMAP_MARGIN=0.10f" "pr6 -DSM_PR=0.6" "sdr3 -DSM_COV=1 -DSM_SDREJ=0.3" "wfwin -DSM_COV=1 -DSM_WF=1 -DSM_WIN=1 -DSM_DK=0.01"; do
  set -- $v; n=sm_$1; shift
  bash bld.sh host $n "$MOV $*" && $PY -I tools/sev.py host_rf_$n --workers 6 > logs/b2_$n.txt 2>&1
done
echo DONE > logs/b2_done.txt
