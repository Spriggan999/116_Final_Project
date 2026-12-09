#!/usr/bin/env bash
cd /tmp; P="python3 /var/tmp/realism-94445/vreal/py/pe.py"
{ echo "== base sensitivity to dropped frames filled with repeats (unaligned)"; for p in 0.03 0.1; do $P cmp base3 '' base3 "VR_DUP=$p" yaw-dev euroc-mh s3-warehouse-dev --w 6; done
} > /var/tmp/realism-94445/vreal/r18.txt 2>&1
echo DONE >> /var/tmp/realism-94445/vreal/r18.txt
