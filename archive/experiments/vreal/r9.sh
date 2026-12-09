#!/usr/bin/env bash
cd /tmp; P="python3 /var/tmp/realism-94445/vreal/py/pe.py"; E="euroc-mh euroc-mh-sim"
until grep -q DONE /var/tmp/realism-94445/vreal/r8.txt; do sleep 10; done
{ $P cmp base2 'VR_GN=0.065' base2 'VR_GN=0.065 VR_CX=2' $E
  $P cmp base2 'VR_GN=0.065' base2 'VR_GN=0.065 VR_K1=0.01' $E
  $P cmp base2 '' base2 'VR_CX=2' $E
  $P cmp base2 '' base2 'VR_K1=0.01' $E
  $P cmp base2 '' base2 'VR_GN=0.065' $E
} > /var/tmp/realism-94445/vreal/r9.txt 2>&1
echo DONE >> /var/tmp/realism-94445/vreal/r9.txt
