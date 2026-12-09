#!/usr/bin/env bash
# Sim(3) metric; M3ED forest variability with mid-flight starts; td candidates
cd /tmp; P="python3 /var/tmp/realism-94445/vreal/py/pe.py"
until grep -q DONE /var/tmp/realism-94445/vreal/r16.txt; do sleep 10; done
{ for k in 150 300 450 600; do for b in tdn03; do $P cmp base2 "VR_SKIP=$k" $b "VR_SKIP=$k" real-m3ed-dev real-euroc-vr-dev --pf; done; done
  echo "== Sim3 unperturbed"; for b in tdn03 tdy; do $P cmp base2 '' $b '' yaw-dev euroc-mh euroc-long s3-warehouse-dev s3-forest-dev; done
} > /var/tmp/realism-94445/vreal/r17.txt 2>&1
echo DONE >> /var/tmp/realism-94445/vreal/r17.txt
