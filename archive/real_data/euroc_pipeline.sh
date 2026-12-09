#!/usr/bin/env bash
# Wait for the machine-hall download, then per sequence: unzip -> convert_euroc.py (60 s episodes) -> 320x240 green feeds.
# Outputs (persistent): /var/tmp/realism-94445/real/{eps/euroc-mh/*.zip, feeds/euroc-mh/<ep>/}.
R=/var/tmp/realism-94445/real; P=/var/tmp/novel-approaches-94445/private
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
VB=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/viobench
until grep -q "ALL DONE" $R/dl_mh.log; do sleep 30; done
mkdir -p $R/eps/euroc-mh $R/feeds/euroc-mh $R/work
for s in MH_01_easy MH_02_easy MH_03_medium MH_04_difficult MH_05_difficult; do
  echo "=== $(date) $s"
  \rm -rf $R/work/$s; mkdir -p $R/work/$s
  unzip -q $R/raw/$s.zip -d $R/work/$s || { echo "unzip failed $s"; continue; }
  d=$(dirname $(find $R/work/$s -maxdepth 3 -type d -name mav0 | head -1))
  $PY $P/convert_euroc.py $d $R/eps/euroc-mh --prefix euroc 2>&1 | grep -v Warning
  \rm -rf $R/work/$s
done
for z in $R/eps/euroc-mh/*.zip; do
  n=$(basename $z .zip); o=$R/feeds/euroc-mh/$n; t=$o.tmp
  [ -f $o/frames.g8 ] && continue
  \rm -rf $t; $VB feed $z -o $t --resolution 320x240 >/dev/null 2>&1 || { echo "feed failed $z"; continue; }
  read nf h w c rows < $t/shape.txt
  $PY -c "import numpy as np; a=np.memmap('$t/frames.u8',dtype=np.uint8,mode='r',shape=($nf,$h,$w,$c)); np.ascontiguousarray(a[...,1]).tofile('$t/frames.g8')" && \rm -f $t/frames.u8 && \mv -f $t $o
  echo "feed $n"
done
echo "=== PIPELINE DONE $(date)"
