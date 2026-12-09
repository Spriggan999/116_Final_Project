#!/bin/bash
# sbrun.sh NAME... : official sandbox on the 6 fuelzips for vins_hik/NAME.wasm -> hik/sb/NAME.log (+ sb/NAME/<ep>/fuel.npy)
V=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches
P=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python; H=/var/tmp/realism-94445/hik
for n in "$@"; do [ -s $H/sb/$n.log ] && grep -q MEAN $H/sb/$n.log && continue; mkdir -p $H/sb
  cd $V/msckf && $P sandbox_eval.py $V/vins_hik/$n.wasm /var/tmp/realism-94445/fuelzips/zips/*.zip --workers ${J:-3} --out $H/sb > $H/sb/$n.log.tmp 2>&1 && mv -f $H/sb/$n.log.tmp $H/sb/$n.log; done
