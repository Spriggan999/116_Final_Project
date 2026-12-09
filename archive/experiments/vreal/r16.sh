#!/usr/bin/env bash
cd /tmp; P="python3 /var/tmp/realism-94445/vreal/py/pe.py"
until grep -q DONE /var/tmp/realism-94445/vreal/r15.txt; do sleep 10; done
{ echo "== CAL unperturbed"; for b in cm15k1 calk1 cm15k03; do $P cmp base2 '' $b '' yaw-dev s3-warehouse-dev real2-dev euroc-mh; done
  echo "== CAL under calibration errors"; for e in "VR_CX=2" "VR_FS=1.02" "VR_K1=0.01" "VR_CX=1 VR_CY=-1 VR_FS=0.99"; do for b in cm15k1 calk1; do $P cmp base2 "$e" $b "$e" yaw-dev s3-warehouse-dev; done; done
} > /var/tmp/realism-94445/vreal/r16.txt 2>&1
echo DONE >> /var/tmp/realism-94445/vreal/r16.txt
