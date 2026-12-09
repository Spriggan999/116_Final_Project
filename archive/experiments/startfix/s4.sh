cd /var/tmp/realism-94445/startfix
M="-DMAH_PRED=2 -DMAH_PRED_RTRIG=6.0f -DRF_OS_ON=1 -DSF_V_ON=1"
declare -A V=( [v3s]="-DSF_V_SIG=0.5" [v3s3]="-DSF_V_SIG=0.3" [v3sm15]="-DSF_V_SIG=0.5 -DSF_V_MAG=1.5" )
./bld.sh host v3s3 "$M ${V[v3s3]}" & ./bld.sh host v3sm15 "$M ${V[v3sm15]}" & wait
for v in v3s v3s3 v3sm15; do for r in 1 2; do ./bld.sh host ${v}_n$r "$M ${V[$v]} -DDET_RR0=$r" & done; done; wait
for p in 0 50; do for s in rsel2 rdev2; do
  RF_PHASE=$p bash run.sh s4_${s}_p${p}_a tools/ev.py sf_C0 sf_v3s sf_v3s3 sf_v3sm15 --suite $s --workers 8
  RF_PHASE=$p bash run.sh s4_${s}_p${p}_b tools/ev.py sf_C1 sf_v3s_n1 sf_v3s3_n1 sf_v3sm15_n1 --suite $s --workers 8
  RF_PHASE=$p bash run.sh s4_${s}_p${p}_c tools/ev.py sf_C2 sf_v3s_n2 sf_v3s3_n2 sf_v3sm15_n2 --suite $s --workers 8
done; done
echo ALLDONE > logs/s4.done
