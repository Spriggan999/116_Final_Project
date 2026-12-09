#!/usr/bin/env bash
# r1: TD_EST (negative-only) checks
cd /tmp; P="python3 /var/tmp/realism-94445/vreal/py/pe.py"; D="s3-dev s3-warehouse-dev s3-forest-dev agile-hard-dev agile-xfast-dev normal-dev"; E="euroc-mh euroc-long euroc-mh-sim"
{
$P cmp base '' tdestn '' $D $E
$P cmp base 'VR_TD=-0.02' tdestn 'VR_TD=-0.02' $E s3-warehouse-dev s3-forest-dev s3-dev
$P cmp base 'VR_TD=-0.04' tdestn 'VR_TD=-0.04' $E s3-warehouse-dev s3-forest-dev
$P cmp base '' base 'VR_TD=-0.04' $E s3-warehouse-dev s3-forest-dev
$P cmp base '' tdestn 'VR_TD=-0.02' $E s3-warehouse-dev s3-forest-dev s3-dev
} > /var/tmp/realism-94445/vreal/r1.txt 2>&1
echo DONE >> /var/tmp/realism-94445/vreal/r1.txt
