#!/usr/bin/env bash
cd /tmp; P="python3 /var/tmp/realism-94445/vreal/py/pe.py"; V=/var/tmp/realism-94445/vreal
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
SB=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/msckf/sandbox_eval.py
bash /var/tmp/realism-94445/learnprior/restore_yaw.sh > /dev/null 2>&1; bash /var/tmp/vit-94445/restore_s3.sh > /dev/null 2>&1
( for w in vreal_dup vreal_td_dup; do $PY $SB $V/$w.wasm /var/tmp/realism-94445/fuelzips/zips/*.zip /dev/shm/vreal_fz/*.zip --workers 2 --out $V/fuel/$w > $V/fuel/$w.log 2>&1; done ) &
{ echo "== DEV check (hashed detection = byte-exact decisions?)"
  $P cmp base3 '' vreal_dup4 '' vreal-natdup-dev yaw-dev s3-dev --w 4
  $P cmp base3 'VR_DUP=0.1' vreal_dup4 'VR_DUP=0.1' yaw-dev euroc-mh s3-warehouse-dev real2-dev --w 4
  echo "== TEST (once)"
  $P cmp base3 '' vreal_dup4 '' s3-test s3-warehouse-test s3-forest-test s4-warehouse s4-forest agile-hard-test agile-xfast-test fresh-hard fresh-xfast heldout test2-hard test2-xfast yaw-test real2-test --w 4
  $P cmp base3 '' vreal_td_dup4 '' s3-test s3-warehouse-test s3-forest-test s4-warehouse s4-forest agile-hard-test agile-xfast-test fresh-hard fresh-xfast heldout test2-hard test2-xfast yaw-test real2-test --w 4
  $P cmp base3 '' vreal_td_dup4 '' real2-test --pf --w 4
} > $V/r25.txt 2>&1
wait; echo DONE >> $V/r25.txt
