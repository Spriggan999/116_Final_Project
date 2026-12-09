cd /var/tmp/realism-94445/realforest
( bash sb.sh rf_os4 ) &
for p in 0 50; do RF_PHASE=$p bash run.sh fin_rtest2_p$p tools/ev.py host_rf_o_mp2t6 host_rf_rf_os4 --suite rtest2 --workers 7 --per; done
wait
echo ALLDONE > logs/final.done
