#!/usr/bin/env bash
cd /tmp; P="python3 /var/tmp/realism-94445/vreal/py/pe.py"; D="s3-dev s3-warehouse-dev s3-forest-dev agile-hard-dev agile-xfast-dev normal-dev euroc-mh euroc-mh-sim"; S="s3-warehouse-dev s3-forest-dev s3-dev euroc-mh"
until grep -q DONE /var/tmp/realism-94445/vreal/r5.txt; do sleep 10; done
{ for b in rad1 rad2 radb; do
  $P cmp base '' $b '' $D
  for e in "VR_CX=2" "VR_FS=1.01" "VR_K1=0.01" "VR_K1=-0.01"; do $P cmp base "$e" $b "$e" $S; done
done; } > /var/tmp/realism-94445/vreal/r6.txt 2>&1
echo DONE >> /var/tmp/realism-94445/vreal/r6.txt
