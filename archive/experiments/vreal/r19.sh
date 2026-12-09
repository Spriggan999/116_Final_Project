#!/usr/bin/env bash
cd /tmp; P="python3 /var/tmp/realism-94445/vreal/py/pe.py"
until grep -q DONE /var/tmp/realism-94445/vreal/r18.txt; do sleep 10; done
{ echo "== DUP_ON vs base3 (unaligned)"; for e in "VR_DUP=0.1" "VR_DUP=0.3" ""; do $P cmp base3 "$e" duph "$e" yaw-dev euroc-mh s3-warehouse-dev real2-dev --w 3; done
  $P cmp base3 "VR_DUP=0.1" dup "VR_DUP=0.1" yaw-dev euroc-mh s3-warehouse-dev real2-dev --w 3
} > /var/tmp/realism-94445/vreal/r19.txt 2>&1
echo DONE >> /var/tmp/realism-94445/vreal/r19.txt
