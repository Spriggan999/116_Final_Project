#!/usr/bin/env bash
# plus9 evaluation: $1 = s5 | old | real
cd /var/tmp/realism-94445/proxy; source /var/tmp/realism-94445/enc/tools/env.sh
B="px9_plus9 px9_plus9_n1"
case $1 in
 s5)  PX_FEEDS=/dev/shm/proxy/feeds $PY tools/rep.py $B --phases 0 3 7 13 --sets s5-room s5-warehouse-m s5-forest s5-forest-y --workers ${W:-6} ;;
 old) PX_RES=/var/tmp/realism-94445/proxy/res_old $PY tools/rep.py $B --phases 0 3 7 13 --sets s3-dev s3-forest-dev s3-forest-dev2 s3-warehouse-dev s3-warehouse-dev2 train-hard train-med yaw-dev --workers ${W:-3} ;;
 real) for ph in 0 50; do for su in rsel2 rdev2; do echo "== phase $ph $su"; RF_PHASE=$ph $PY tools/ev9.py g2_D px9_plus9 --suite $su --workers ${W:-3} --per; done; done ;;
esac
echo "RUN9 $1 DONE $(date +%T)"
