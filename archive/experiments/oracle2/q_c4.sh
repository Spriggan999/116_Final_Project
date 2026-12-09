cd /var/tmp/realism-94445/oracle2; source sets.sh
P="--phases 0 7 3 13 --sets $SETS --workers 5"
bash run.sh dco_sims tools/rep.py host_rf_or_dco host_rf_or_dco_s1 host_rf_or_dco_s4 host_rf_or_dco_p1 $P
ENC_SIDE=/tmp/or2-94445/side_d10 bash run.sh drel_sims tools/rep.py host_rf_or_drel host_rf_or_drel_n1 $P --tag _d
ENC_SIDE=/tmp/or2-94445/side_d10 bash run.sh d3_sims tools/rep.py host_rf_or_d3 host_rf_or_d3_n1 $P --tag _d
ENC_SIDE=/tmp/or2-94445/side_d10 ENC_PERT_FBIAS=0.1 bash run.sh sc1_sims tools/rep.py host_rf_or_sc1 host_rf_or_sc1_n1 $P --tag _f1
ENC_SIDE=/tmp/or2-94445/side_d10 ENC_PERT_FBIAS=0.2 bash run.sh sc2_sims tools/rep.py host_rf_or_sc2 host_rf_or_sc2_n1 $P --tag _f2
for su in rsel2 rdev2; do
  ENC_SIDE=/tmp/or2-94445/side_d10 ENC_PERT_FBIAS=0.1 bash run.sh sc1_real_$su tools/ev.py host_rf_o_mp2t6 host_rf_or_sc1 --suite $su --workers 5 --per
  ENC_SIDE=/tmp/or2-94445/side_d10 ENC_PERT_FBIAS=0.2 bash run.sh sc2_real_$su tools/ev.py host_rf_o_mp2t6 host_rf_or_sc2 --suite $su --workers 5 --per
done
OR_IMU=/tmp/or2-94445/imu OR_CLEAN=1 bash run.sh clean_sims tools/rep.py host_rf_or_tb host_rf_or_tb_n1 $P --tag _clean
OR_IMU=/tmp/or2-94445/imu OR_BIAS=1 bash run.sh bias_sims tools/rep.py host_rf_or_tb host_rf_or_tb_n1 $P --tag _bias
OR_IMU=/tmp/or2-94445/imu bash run.sh grav_sims tools/rep.py host_rf_or_grav host_rf_or_grav_n1 $P
ENC_SIDE=/tmp/or2-94445/side_fl bash run.sh lk3_sims tools/rep.py host_rf_or_lk3 host_rf_or_lk3_n1 $P
OR_IMU=/tmp/or2-94445/imu bash run.sh v0_sims tools/rep.py host_rf_or_v0 host_rf_or_v0_n1 $P
echo ALLDONE > logs/q_c.done
