#!/usr/bin/env bash
# real3: render flights with gen_v7.py and convert to green 320x240 feeds in real3/feeds/<set>/<episode> (raw, persistent).
#   source render7.sh; one SET SCENE.glb TIER "SEG,SPIN" SEED NEPS "EXTRA" ; env GEN_DUR GEN_FOV GEN_FOVR GEN_CAMERA GEN_GYRO_NOISE GEN_ACC_NOISE
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
VB=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/viobench
R=/var/tmp/realism-94445/real3
export GEN_OUT_ROOT=$R/eps
mkdir -p $R/eps $R/feeds
feed() { local z=$1 set=$2 n o t; n=$(basename $z .zip); o=$R/feeds/$set/$n; t=$o.tmp; [ -f $o/frames.g8 ] && return
  rm -rf $t; $VB feed $z -o $t --resolution 320x240 >/dev/null 2>&1 || { echo "feed failed $z"; return; }
  read nf h w c rows < $t/shape.txt
  $PY -c "import numpy as np; a=np.memmap('$t/frames.u8',dtype=np.uint8,mode='r',shape=($nf,$h,$w,$c)); np.ascontiguousarray(a[...,1]).tofile('$t/frames.g8')" && rm -f $t/frames.u8 && mv -f $t $o
  $PY -c "import zipfile,json,sys; z=zipfile.ZipFile('$z'); m=[n for n in z.namelist() if n.endswith('meta.json') or n.endswith('config.json')]; [open('$o/src_'+n.replace('/','_'),'wb').write(z.read(n)) for n in m if z.getinfo(n).file_size<2e6]" 2>/dev/null; }
one() {  # set scene tier yaw seed neps extra
  local set=$1 sc=$2 tier=$3 yw=$4 seed=$5 ne=${6:-2} ex=$7 stem=$(basename $2 .glb)
  [ $(ls -d $R/feeds/$set/*$stem-* 2>/dev/null | grep -v tmp | wc -l) -ge $ne ] && { echo "skip $set $stem"; return; }
  echo "=== $(date +%T) $set $stem $tier yaw $yw dur ${GEN_DUR:-60} fov ${GEN_FOV:-105}+-${GEN_FOVR:-30} cam ${GEN_CAMERA:-blur}"
  export GEN_SPOOL=/dev/shm/real3-spool/$set; rm -rf $GEN_SPOOL; mkdir -p $GEN_SPOOL   # one spool per set: parallel queues must not share it
  rm -rf $R/eps/$set; GEN_EXTRA="$ex" IG_YAW="$yw" timeout -k 10 3600 $PY $R/tools/gen_v7.py $set $tier 2.5 $seed $ne $sc 2>&1 | grep -E "steps \(|rror|crash"
  for z in $R/eps/$set/*.zip; do [ -f "$z" ] && feed $z $set && rm -f $z; done
  rm -rf $GEN_SPOOL
}
