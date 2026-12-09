cd /var/tmp/realism-94445/drstart
for p in 0 50; do for s in rsel2 rdev2; do
  RF_PHASE=$p bash run.sh v_${s}_p$p tools/ev.py host_rf_rf_os4 dr_drf --suite $s --workers 6 --per
  RF_PHASE=$p bash run.sh v1_${s}_p$p tools/ev.py host_rf_rf_os4_n1 dr_drf_n1 --suite $s --workers 6
  RF_PHASE=$p bash run.sh v2_${s}_p$p tools/ev.py host_rf_rf_os4_n2 dr_drf_n2 --suite $s --workers 6
done; done
RF_PHASE=0 bash run.sh v_sim_p0 tools/ev.py host_rf_rf_os4 dr_drf --suite sim --workers 6 --per
echo ALLDONE > logs/val.done
