cd /var/tmp/realism-94445/longdrift
for p in 0 50; do for s in rsel2 rdev2; do
  RF_PHASE=$p bash run.sh s2_${s}_p${p}_a tools/ev.py ld_D0 ld_m96 --suite $s --workers 14 --per
  RF_PHASE=$p bash run.sh s2_${s}_p${p}_b tools/ev.py ld_D1 ld_m96_n1 --suite $s --workers 14 --per
  RF_PHASE=$p bash run.sh s2_${s}_p${p}_c tools/ev.py ld_D2 ld_m96_n2 --suite $s --workers 14 --per
done; done
echo ALLDONE > logs/s2.done
