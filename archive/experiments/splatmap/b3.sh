#!/usr/bin/env bash
# batch 3: oracle (drift-free map) ceiling, skip 0 only
cd /var/tmp/realism-94445/splatmap; source /var/tmp/realism-94445/enc/tools/env.sh
until [ -f logs/b2_done.txt ]; do sleep 20; done
MOV="-DMOV_ON=1 -DMOV_DSIG=2.0 -DMOV_T=100 -DMOV_Z0=4.5 -DMOV_V2=1.0"
bash bld.sh host sm_orc "$MOV -DSM_DIAG=1 -DSM_ORACLE=1" && SEV_GT=1 $PY -I tools/sev.py host_rf_sm_orc --reps 0 --workers 6 > logs/b3_orc.txt 2>&1
bash bld.sh host sm_orcz "$MOV -DSM_DIAG=1 -DSM_ORACLE=1 -DMAP_ZMAX=20.0 -DMAP_T=60.0" && SEV_GT=1 $PY -I tools/sev.py host_rf_sm_orcz --reps 0 --workers 6 > logs/b3_orcz.txt 2>&1
echo DONE > logs/b3_done.txt
