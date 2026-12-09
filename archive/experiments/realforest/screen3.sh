cd /var/tmp/realism-94445/realforest
while [ ! -f logs/screen2.done ]; do sleep 20; done
M="-DMAH_PRED=2 -DMAH_PRED_RTRIG=6.0f"
./bld.sh host rf_g971 "$M -DRF_G=9.71" & ./bld.sh host rf_def2 "$M" & wait
B="host_rf_o_mp2t6 host_rf_rf_def2 host_rf_rf_g971"
for s in rsel2 rdev2; do EV_KEEP=1 bash run.sh s3_${s}_p0 tools/ev.py $B --suite $s --workers 9 --per; done
echo ALLDONE > logs/screen3.done
