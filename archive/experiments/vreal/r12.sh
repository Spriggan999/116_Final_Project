#!/usr/bin/env bash
cd /tmp; P="python3 /var/tmp/realism-94445/vreal/py/pe.py"; D="s3-dev s3-warehouse-dev s3-forest-dev agile-hard-dev agile-xfast-dev normal-dev euroc-mh euroc-long euroc-mh-sim"; S="s3-warehouse-dev s3-forest-dev s3-dev euroc-mh euroc-mh-sim"
until grep -q DONE /var/tmp/realism-94445/vreal/r11.txt; do sleep 10; done
{ $P cmp base2 '' rse '' $D
  $P cmp tdn03 '' rse '' $D
  for e in "VR_RS=0.03" "VR_RS=0.02" "VR_RS=0.03 VR_TD=-0.02"; do $P cmp base2 "$e" rse "$e" $S; done
  $P cmp base2 "VR_RS=0.03" rsc30 "VR_RS=0.03" euroc-mh-sim
} > /var/tmp/realism-94445/vreal/r12.txt 2>&1
echo DONE >> /var/tmp/realism-94445/vreal/r12.txt
