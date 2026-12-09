cd /var/tmp/realism-94445/startfix
M="-DMAH_PRED=2 -DMAH_PRED_RTRIG=6.0f -DRF_OS_ON=1 -DSF_V_ON=1"
./bld.sh host v3 "$M" & ./bld.sh host v2 "$M -DSF_V_N=2" & ./bld.sh host v3m9 "$M -DSF_V_MAG=0.9" & ./bld.sh host v3s "$M -DSF_V_SIG=0.5" & wait
B="sf_C0 sf_v3 sf_v2 sf_v3m9 sf_v3s"
for s in rsel2 rdev2; do RF_PHASE=0 bash run.sh s3_${s}_p0 tools/ev.py $B --suite $s --workers 8; done
echo ALLDONE > logs/s3.done
