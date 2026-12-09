#!/usr/bin/env bash
cd /tmp; P="python3 /var/tmp/realism-94445/vreal/py/pe.py"; S="s3-warehouse-dev s3-forest-dev s3-dev euroc-mh"
until grep -q DONE /var/tmp/realism-94445/vreal/r9.txt; do sleep 10; done
{ $P cmp base2 'VR_RS=0.03' rsc30 'VR_RS=0.03' $S
  $P cmp base2 '' rsc30 '' $S
  $P cmp base2 '' base2 'VR_RS=0.03' $S
} > /var/tmp/realism-94445/vreal/r10.txt 2>&1
echo DONE >> /var/tmp/realism-94445/vreal/r10.txt
