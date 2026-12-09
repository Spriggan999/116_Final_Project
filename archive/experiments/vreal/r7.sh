#!/usr/bin/env bash
cd /tmp; P="python3 /var/tmp/realism-94445/vreal/py/pe.py"; D="s3-dev s3-warehouse-dev s3-forest-dev agile-hard-dev normal-dev euroc-mh"
until grep -q DONE /var/tmp/realism-94445/vreal/r6.txt; do sleep 10; done
{ for b in v0w v0wt; do for e in "VR_SKIP=400" "VR_SKIP=200" ""; do $P cmp base2 "$e" $b "$e" $D; done; done; } > /var/tmp/realism-94445/vreal/r7.txt 2>&1
echo DONE >> /var/tmp/realism-94445/vreal/r7.txt
