#!/usr/bin/env bash
cd /tmp; P="python3 /var/tmp/realism-94445/vreal/py/pe.py"
until grep -q DONE /var/tmp/realism-94445/vreal/r14.txt; do sleep 10; done
{ echo "== TJ allowance unperturbed"; for b in tj10 tj05 tj20; do $P cmp base2 '' $b '' real2-dev euroc-mh euroc-long yaw-dev s3-warehouse-dev s3-forest-dev --w 4; done
  echo "== TJ allowance under VR_TJ 12 ms"; for b in tj10 tj20; do $P cmp base2 'VR_TJ=0.012' $b 'VR_TJ=0.012' yaw-dev euroc-mh s3-warehouse-dev --w 4; done
} > /var/tmp/realism-94445/vreal/r15.txt 2>&1
echo DONE >> /var/tmp/realism-94445/vreal/r15.txt
