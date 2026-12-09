cd /var/tmp/realism-94445/drstart
for p in 0 50; do for s in rsel2 rdev2; do
  RF_PHASE=$p bash run.sh D_${s}_p$p tools/ev.py dr_D dr_Ddrf --suite $s --workers ${W:-3}
  RF_PHASE=$p bash run.sh D1_${s}_p$p tools/ev.py dr_D_n1 dr_Ddrf_n1 --suite $s --workers ${W:-3}
  RF_PHASE=$p bash run.sh D2_${s}_p$p tools/ev.py dr_D_n2 dr_Ddrf_n2 --suite $s --workers ${W:-3}
done; done
echo ALLDONE > logs/valD.done
