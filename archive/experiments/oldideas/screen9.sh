cd /var/tmp/realism-94445/oldideas
SETS="s3-dev s3-warehouse-dev s3-forest-dev s3-warehouse-dev2 s3-forest-dev2 yaw-dev train-hard train-med r3-v7f-dev r3-v8f-dev"
( ./bld.sh wasm o_mp2t6 "-DMAH_PRED=2 -DMAH_PRED_RTRIG=6.0f" && bash sb.sh o_mp2t6 > logs/sb_o_mp2t6.txt 2>&1; echo SBDONE >> logs/sb_o_mp2t6.txt ) &
bash run.sh s9_sims_a tools/rep.py host_rf_o_mp2t6 --phases 3 13 --sets $SETS --workers 4
bash run.sh s9_sims_b tools/rep.py host_rf_o_mp2t6_n1 host_rf_o_mp2t6_n2 --phases 0 7 3 13 --sets $SETS --workers 6
wait; echo ALLDONE > logs/screen9.done
