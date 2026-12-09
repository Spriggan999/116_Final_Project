#!/usr/bin/env bash
cd /tmp; P="python3 /var/tmp/realism-94445/vreal/py/pe.py"; S="s3-warehouse-dev s3-forest-dev s3-dev euroc-mh"
until grep -q DONE /var/tmp/realism-94445/vreal/r3.txt; do sleep 10; done
{ for e in "VR_CX=1" "VR_CX=2" "VR_CY=2" "VR_FS=0.99" "VR_FS=1.01" "VR_K1=0.01" "VR_K1=-0.01" "VR_ROT=0.5,0,0" "VR_ROT=0,0.5,0" "VR_ROT=0,0,0.5"; do $P cmp base '' base "$e" $S; done; } > /var/tmp/realism-94445/vreal/r4.txt 2>&1
echo DONE >> /var/tmp/realism-94445/vreal/r4.txt
