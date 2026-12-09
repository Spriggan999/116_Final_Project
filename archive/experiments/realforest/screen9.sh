cd /var/tmp/realism-94445/realforest
M="-DMAH_PRED=2 -DMAH_PRED_RTRIG=6.0f"
./bld.sh host rf_tx7 "$M -DTD_ON=1 -DTD_FIX=0.007 -DTD_XM=1" & ./bld.sh host rf_txe "$M -DTD_ON=1 -DTD_EST=1 -DTD_XM=1 -DTD_MAX=0.03 -DTD_MAXP=0.03 -DTD_KI=0.3" &
./bld.sh host rf_txeos "$M -DTD_ON=1 -DTD_EST=1 -DTD_XM=1 -DTD_MAX=0.03 -DTD_MAXP=0.03 -DTD_KI=0.3 -DRF_OS_ON=1" & wait
while [ ! -f logs/screen8.done ]; do sleep 20; done
B="host_rf_o_mp2t6 host_rf_rf_tx7 host_rf_rf_txe host_rf_rf_txeos"
for s in rsel2 rdev2; do bash run.sh s9_${s}_p0 tools/ev.py $B --suite $s --workers 9 --per; done
echo ALLDONE > logs/screen9.done
