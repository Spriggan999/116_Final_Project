#!/usr/bin/env bash
# batch 4: creation-drift weighting and earlier map freeze (oracle says map-point drift limits forests)
cd /var/tmp/realism-94445/splatmap; source /var/tmp/realism-94445/enc/tools/env.sh
until [ -f logs/b3_done.txt ]; do sleep 20; done
MOV="-DMOV_ON=1 -DMOV_DSIG=2.0 -DMOV_T=100 -DMOV_Z0=4.5 -DMOV_V2=1.0"
for v in "ck5 -DSM_COV=1 -DSM_WF=1 -DSM_CK=0.005" "ck10 -DSM_COV=1 -DSM_WF=1 -DSM_CK=0.01" "t10 -DMAP_T=10.0" "t15 -DMAP_T=15.0" "ck20 -DSM_COV=1 -DSM_WF=1 -DSM_CK=0.02"; do
  set -- $v; n=sm_$1; shift
  bash bld.sh host $n "$MOV $*" && $PY -I tools/sev.py host_rf_$n --workers 6 > logs/b4_$n.txt 2>&1
done
echo DONE > logs/b4_done.txt
