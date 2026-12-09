cd /var/tmp/realism-94445/oracle2; until [ -f logs/imu_or.done ]; do sleep 30; done
c() { t=$1; shift; D=""; for n in "$@"; do for p in 0 7 3 13; do D="$D ${n}${t}_p$p"; done; done; echo "$D"; }
bash tools/cmpd.sh clean_avg8 $(c _clean or_tb or_tb_n1)
bash tools/cmpd.sh bias_avg8 $(c _bias or_tb or_tb_n1)
bash tools/cmpd.sh grav_avg8 $(c "" or_grav or_grav_n1)
bash tools/cmpd.sh lk3_avg8 $(c "" or_lk3 or_lk3_n1)
bash tools/cmpd.sh v0_avg8 $(c "" or_v0 or_v0_n1)
