cd /var/tmp/realism-94445/longdrift
for v in -5 -2.5 2.5 5; do EV_KEEP=1 VR_CY=$v EV_TAG=cy$v bash run.sh s1_cy$v tools/ev.py ld_D0 ld_D0 --suite long --workers 12 --per; done
for v in -1 1; do EV_KEEP=1 VR_ROT=$v,0,0 EV_TAG=rx$v bash run.sh s1_rx$v tools/ev.py ld_D0 ld_D0 --suite long --workers 12 --per; done
echo ALLDONE > logs/s1.done
