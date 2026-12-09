cd /var/tmp/realism-94445/startfix
M="-DMAH_PRED=2 -DMAH_PRED_RTRIG=6.0f -DRF_OS_ON=1"
./bld.sh host g20 "$M -DSF_G_ON=1 -DSF_G_N=20" &
./bld.sh host g20s "$M -DSF_G_ON=1 -DSF_G_N=20 -DSF_G_SIG=0.05" &
./bld.sh host g10 "$M -DSF_G_ON=1 -DSF_G_N=10" &
./bld.sh host o4r "$M -DSF_OUT_ON=1 -DSF_OUT_K=4 -DSF_OUT_RAMP=1" &
wait
./bld.sh host hs5 "$M -DRF_HS_ON=1 -DRF_HS=0.5" &
./bld.sh host g20o "$M -DSF_G_ON=1 -DSF_G_N=20 -DSF_OUT_ON=1 -DSF_OUT_K=4 -DSF_OUT_RAMP=1" &
./bld.sh host g20h "$M -DSF_G_ON=1 -DSF_G_N=20 -DRF_HS_ON=1 -DRF_HS=0.5" &
./bld.sh host Cx "$M" &
wait
B="sf_C0 sf_Cx sf_g20 sf_g20s sf_g10 sf_o4r sf_hs5 sf_g20o sf_g20h"
for s in rsel2 rdev2; do RF_PHASE=0 bash run.sh s1_${s}_p0 tools/ev.py $B --suite $s --workers 8; done
echo ALLDONE > logs/s1.done
