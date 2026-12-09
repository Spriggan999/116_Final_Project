#!/usr/bin/env bash
# candidates built with the current runner (VR_SKIP/VR_DUP); unaligned; mid-flight starts for more real samples
cd /tmp; P="python3 /var/tmp/realism-94445/vreal/py/pe.py"
until grep -q DONE /var/tmp/realism-94445/vreal/r19.txt; do sleep 15; done
{ echo "== tdduph vs base3, unperturbed"; $P cmp base3 '' tdduph '' yaw-dev s3-warehouse-dev s3-forest-dev euroc-mh euroc-long real2-dev --w 4
  echo "== mid-flight starts (real dev)"; for k in 150 300 450 600; do $P cmp base3 "VR_SKIP=$k" tdduph "VR_SKIP=$k" real2-dev --pf --w 4; done
  for k in 150 300 450 600; do $P cmp base3 "VR_SKIP=$k" duph "VR_SKIP=$k" real2-dev --w 4; done
} > /var/tmp/realism-94445/vreal/r21.txt 2>&1
echo DONE >> /var/tmp/realism-94445/vreal/r21.txt
