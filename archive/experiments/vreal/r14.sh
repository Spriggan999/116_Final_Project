#!/usr/bin/env bash
cd /tmp; P="python3 /var/tmp/realism-94445/vreal/py/pe.py"
until grep -q DONE /var/tmp/realism-94445/vreal/r13.txt; do sleep 10; done
{ echo "== base sensitivity to frame-time jitter (resampling-like)"; for j in 0.006 0.012; do $P cmp base2 '' base2 "VR_TJ=$j" yaw-dev euroc-mh s3-warehouse-dev; done
} > /var/tmp/realism-94445/vreal/r14.txt 2>&1
echo DONE >> /var/tmp/realism-94445/vreal/r14.txt
