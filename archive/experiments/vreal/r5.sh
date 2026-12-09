#!/usr/bin/env bash
cd /tmp; P="python3 /var/tmp/realism-94445/vreal/py/pe.py"; D="s3-dev s3-warehouse-dev s3-forest-dev agile-hard-dev agile-xfast-dev normal-dev"; E="euroc-mh euroc-long euroc-mh-sim"; S="s3-warehouse-dev s3-forest-dev s3-dev"
until grep -q DONE /var/tmp/realism-94445/vreal/r4.txt; do sleep 10; done
{ for b in tdn1 tdn03 tdn1p; do
  $P cmp base '' $b '' $D $E
  for td in -0.02 -0.05 0.02; do $P cmp base "VR_TD=$td" $b "VR_TD=$td" $E $S; done
done; } > /var/tmp/realism-94445/vreal/r5.txt 2>&1
echo DONE >> /var/tmp/realism-94445/vreal/r5.txt
