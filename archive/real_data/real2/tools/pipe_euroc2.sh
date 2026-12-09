#!/usr/bin/env bash
# EuRoC Vicon rooms: stream cam0/imu0/GT out of the nested zips -> convert (whole sequence, <=120 s pieces) -> green feeds -> delete raw.
# Resumable: a sequence with feeds/all/.done_<seq> is skipped. Run: setsid nohup bash pipe_euroc.sh >> ../logs/euroc.log 2>&1 &
R=/var/tmp/realism-94445/real2; T=$R/tools
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
VB=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/viobench
U1=https://www.research-collection.ethz.ch/server/api/core/bitstreams/02ecda9a-298f-498b-970c-b7c44334d880/content
U2=https://www.research-collection.ethz.ch/server/api/core/bitstreams/ea12bc01-3677-4b4c-853d-87c7870b8c44/content
mkdir -p $R/feeds/all $R/eps $R/dl
feed() {  # zip -> feeds/all/<name>
  z=$1; n=$(basename $z .zip); o=$R/feeds/all/$n; t=$o.tmp
  [ -f $o/frames.g8 ] && return
  rm -rf $t; $VB feed $z -o $t --resolution 320x240 >/dev/null 2>&1 || { echo "feed failed $z"; return; }
  read nf h w c rows < $t/shape.txt
  $PY -I -c "import numpy as np; a=np.memmap('$t/frames.u8',dtype=np.uint8,mode='r',shape=($nf,$h,$w,$c)); np.ascontiguousarray(a[...,1]).tofile('$t/frames.g8')" && rm -f $t/frames.u8 && mv -f $t $o
  echo "feed $n $nf frames"
}
SEQS=${@:-V1_01_easy V1_02_medium V1_03_difficult V2_01_easy V2_02_medium V2_03_difficult}
for s in $SEQS; do
  [ -f $R/feeds/all/.done_$s ] && continue
  mkdir $R/dl/lock_$s 2>/dev/null || { echo "skip $s (locked by another worker; rmdir $R/dl/lock_$s if stale)"; continue; }
  echo "=== $(date) $s  free $(df --output=avail -h / | tail -1)"
  U=$U1; [[ $s == V2* ]] && U=$U2
  D=$R/dl/$s
  if [ ! -f $D/.complete ]; then rm -rf $D; mkdir -p $D
    $PY -I $T/rzipstream.py $U "$s/$s.zip" $D mav0/cam0/ mav0/imu0/ mav0/state_groundtruth_estimate0/ || { echo "download failed $s"; continue; }
  fi
  d=$(dirname $(find $D -maxdepth 3 -type d -name mav0 | head -1)); mv $d $D/$s 2>/dev/null; d=$D/$s; [ -d $d/mav0 ] || d=$(dirname $(find $D -maxdepth 3 -type d -name mav0 | head -1))
  mkdir -p $R/eps/$s
  $PY -I $T/convert_euroc2.py $d $R/eps/$s --prefix euroc --seconds 0 2>&1 | grep -v -i "warning\|loadtxt"
  for z in $R/eps/$s/*.zip; do feed $z; done
  ls $R/feeds/all | grep -q "$s" && { touch $R/feeds/all/.done_$s; rm -rf $D $R/eps/$s; }
  rmdir $R/dl/lock_$s
done
echo "=== EUROC DONE $(date)"
