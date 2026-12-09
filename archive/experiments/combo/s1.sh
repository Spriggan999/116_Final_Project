cd /var/tmp/realism-94445/combo
F="-DMAH_PRED=2 -DMAH_PRED_RTRIG=6.0f"; E="-DEA_ON=1 -DEA_G=0.5 -DEA_Q=0.65 -DEA_T=100"
( ./bld.sh wasm cmb_B_ea "$F $E" && bash sb.sh cmb_B_ea; echo SBDONE >> logs/sb_cmb_B_ea.txt ) &
B="host_rf_o_mp2t6 host_rf_cmb_B host_rf_cmb_B_ea host_rf_cmb_B_ea_n1 host_rf_cmb_B_ea_n2"
for p in 0 50; do for s in rsel2 rdev2; do RF_PHASE=$p bash run.sh c1_${s}_p$p tools/ev.py $B --suite $s --workers 5 --per; done; done
SETS="s3-dev s3-warehouse-dev s3-forest-dev s3-warehouse-dev2 s3-forest-dev2 yaw-dev train-hard train-med r3-v7f-dev r3-v8f-dev"
bash run.sh c1_sims tools/rep.py host_rf_cmb_B_ea host_rf_cmb_B_ea_n1 host_rf_cmb_B_ea_n2 --phases 0 7 3 13 --sets $SETS --workers 5
wait; echo ALLDONE > logs/s1.done
