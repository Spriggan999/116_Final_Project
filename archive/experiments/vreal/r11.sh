#!/usr/bin/env bash
cd /tmp; P="python3 /var/tmp/realism-94445/vreal/py/pe.py"; E="euroc-mh euroc-long euroc-mh-sim"; S="s3-warehouse-dev s3-forest-dev s3-dev"
until grep -q DONE /var/tmp/realism-94445/vreal/r10.txt; do sleep 10; done
{ for b in tdx03 tdx1; do for td in -0.08 -0.03 -0.01; do $P cmp base2 "VR_TD=$td" $b "VR_TD=$td" $E $S; done; done
  $P cmp base2 '' base2 'VR_TD=-0.08' $E $S
} > /var/tmp/realism-94445/vreal/r11.txt 2>&1
echo DONE >> /var/tmp/realism-94445/vreal/r11.txt
