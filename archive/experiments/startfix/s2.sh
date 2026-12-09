cd /var/tmp/realism-94445/startfix
M="-DMAH_PRED=2 -DMAH_PRED_RTRIG=6.0f -DRF_OS_ON=1"
declare -A V=( [g20]="-DSF_G_ON=1 -DSF_G_N=20" [g10]="-DSF_G_ON=1 -DSF_G_N=10" [g40]="-DSF_G_ON=1 -DSF_G_N=40" [g20p]="-DSF_G_ON=1 -DSF_G_N=20 -DSF_G_PROG=2" )
./bld.sh host g40 "$M ${V[g40]}" & ./bld.sh host g20p "$M ${V[g20p]}" & ./bld.sh host Cn3 "$M -DDET_RR0=3" & wait
for v in g20 g10 g40 g20p; do for r in 1 2; do ./bld.sh host ${v}_n$r "$M ${V[$v]} -DDET_RR0=$r" & done; done; wait
B="sf_C0 sf_g20 sf_g10 sf_g40 sf_g20p sf_Cn3"
B1="sf_C1 sf_g20_n1 sf_g10_n1 sf_g40_n1 sf_g20p_n1"
B2="sf_C2 sf_g20_n2 sf_g10_n2 sf_g40_n2 sf_g20p_n2"
for p in 0 50; do for s in rsel2 rdev2; do
  RF_PHASE=$p bash run.sh s2_${s}_p${p}_a tools/ev.py $B --suite $s --workers 8
  RF_PHASE=$p bash run.sh s2_${s}_p${p}_b tools/ev.py $B1 --suite $s --workers 8
  RF_PHASE=$p bash run.sh s2_${s}_p${p}_c tools/ev.py $B2 --suite $s --workers 8
done; done
echo ALLDONE > logs/s2.done
