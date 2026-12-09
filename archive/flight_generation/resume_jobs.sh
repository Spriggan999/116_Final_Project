#!/usr/bin/env bash
# Resume the realism jobs after a session end (all steps skip finished work).
P=/var/tmp/novel-approaches-94445/private; R=/var/tmp/realism-94445
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
VB=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/viobench
# 1. EuRoC MH_03 (the only sequence not yet converted)
if [ ! -f $R/real/feeds/euroc-mh/euroc-MH_03_medium-01/frames.g8 ]; then
  \rm -rf $R/real/work3; mkdir -p $R/real/work3/MH_03_medium
  unzip -q -o $R/real/raw/MH_03_medium.zip -d $R/real/work3/MH_03_medium
  $PY $P/convert_euroc.py $R/real/work3/MH_03_medium $R/real/eps/euroc-mh --prefix euroc 2>&1 | grep -E "episodes|zip:|Error"
  \rm -rf $R/real/work3
  for z in $R/real/eps/euroc-mh/euroc-MH_03_medium-*.zip; do
    n=$(basename $z .zip); o=$R/real/feeds/euroc-mh/$n; t=$o.tmp; [ -f $o/frames.g8 ] && continue
    \rm -rf $t; $VB feed $z -o $t --resolution 320x240 >/dev/null 2>&1
    read nf h w c rows < $t/shape.txt
    $PY -c "import numpy as np; a=np.memmap('$t/frames.u8',dtype=np.uint8,mode='r',shape=($nf,$h,$w,$c)); np.ascontiguousarray(a[...,1]).tofile('$t/frames.g8')" && \rm -f $t/frames.u8 && \mv -f $t $o
    echo "feed $n"
  done
fi
echo "=== EUROC DONE $(date)"
bash $P/euroc_simframe.sh
# 2. realistic-scene evaluation flights
bash $P/gen_s3real_p.sh
