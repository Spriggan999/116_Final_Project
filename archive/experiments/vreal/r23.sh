#!/usr/bin/env bash
cd /tmp; P="python3 /var/tmp/realism-94445/vreal/py/pe.py"
bash /var/tmp/realism-94445/learnprior/restore_yaw.sh > /dev/null 2>&1; bash /var/tmp/vit-94445/restore_s3.sh > /dev/null 2>&1
{ echo "== natural repeats in simulated dev/train flights (16): byte-exact rows (DUP_ON 3) + hold, max run"; for b in dup3h dup3m1 dup3m2 dup3m4; do $P cmp base3 '' $b '' vreal-natdup-dev; done
  echo "== injected repeats"; for b in dup3m1 dup3m2 dup3h; do $P cmp base3 'VR_DUP=0.1' $b 'VR_DUP=0.1' yaw-dev euroc-mh s3-warehouse-dev real2-dev; done
} > /var/tmp/realism-94445/vreal/r23.txt 2>&1
echo DONE >> /var/tmp/realism-94445/vreal/r23.txt
