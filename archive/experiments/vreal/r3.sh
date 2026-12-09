#!/usr/bin/env bash
cd /tmp; P="python3 /var/tmp/realism-94445/vreal/py/pe.py"; D="s3-dev s3-warehouse-dev s3-forest-dev agile-hard-dev agile-xfast-dev normal-dev"; E="euroc-mh euroc-long euroc-mh-sim"; S="s3-warehouse-dev s3-forest-dev s3-dev"
{
$P cmp base '' tdobs1 '' $D $E
for td in 0.02 0.04 -0.02; do $P cmp base "VR_TD=$td" tdobs1 "VR_TD=$td" $E $S; done
$P cmp tdestn "VR_TD=-0.02" tdobs1 "VR_TD=-0.02" $E $S
} > /var/tmp/realism-94445/vreal/r3.txt 2>&1
echo DONE >> /var/tmp/realism-94445/vreal/r3.txt
