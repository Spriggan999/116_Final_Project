#!/usr/bin/env bash
# EuRoC machine hall re-expressed in a simulator-like body frame (convert_euroc.py --simframe) -> set euroc-mh-sim. Resumable.
R=/var/tmp/realism-94445/real; P=/var/tmp/novel-approaches-94445/private
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
VB=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/viobench
mkdir -p $R/eps/euroc-mh-sim $R/feeds/euroc-mh-sim
for s in MH_01_easy MH_02_easy MH_03_medium MH_04_difficult MH_05_difficult; do
  ls $R/eps/euroc-mh-sim/eurocsim-$s-00.zip >/dev/null 2>&1 && continue
  echo "=== $(date) $s"; \rm -rf $R/worksf; mkdir -p $R/worksf/$s
  unzip -q -o $R/raw/$s.zip -d $R/worksf/$s
  d=$(dirname $(find $R/worksf/$s -maxdepth 3 -type d -name mav0 | head -1))
  if [ "$(basename $d)" != "$s" ]; then \mv -f $d $R/worksf/tmp_$s; \rm -rf $R/worksf/$s; \mv -f $R/worksf/tmp_$s $R/worksf/$s; d=$R/worksf/$s; fi
  $PY $P/convert_euroc.py $d $R/eps/euroc-mh-sim --prefix eurocsim --simframe 2>&1 | grep -E "simframe|episodes|zip:|Error"
  \rm -rf $R/worksf
done
for z in $R/eps/euroc-mh-sim/*.zip; do
  n=$(basename $z .zip); o=$R/feeds/euroc-mh-sim/$n; t=$o.tmp; [ -f $o/frames.g8 ] && continue
  \rm -rf $t; $VB feed $z -o $t --resolution 320x240 >/dev/null 2>&1
  read nf h w c rows < $t/shape.txt
  $PY -c "import numpy as np; a=np.memmap('$t/frames.u8',dtype=np.uint8,mode='r',shape=($nf,$h,$w,$c)); np.ascontiguousarray(a[...,1]).tofile('$t/frames.g8')" && \rm -f $t/frames.u8 && \mv -f $t $o
  echo "feed $n"
done
echo "=== SIMFRAME DONE $(date)"
