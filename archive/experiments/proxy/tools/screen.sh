#!/usr/bin/env bash
# IMU-only size screen of HSSD houses (4 xfast flights each) -> /dev/shm/proxy/screen/*.npz ; done markers in proxy/screen_done (persistent)
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python; X=/var/tmp/realism-94445/proxy
mkdir -p $X/screen_done /dev/shm/proxy/screen
part=$1; np=$2; i=0
while read s; do i=$((i+1)); [ $((i % np)) -eq $part ] || continue
  [ -f $X/screen_done/$s ] && continue
  IG_INST=4 timeout 600 $PY $X/tools/imugen_s5.py /dev/shm/proxy/screen xfast 2.5 $((7000+i)) 4 $s > $X/logs/screen_$part.log 2>&1
  $PY - <<PY >> $X/screen_stats.txt
import numpy as np, glob
r=[]
for f in glob.glob('/dev/shm/proxy/screen/$s-*.npz'):
    z=np.load(f); p=z['gt'][:,:3]-z['gt'][0,:3]; v=np.linalg.norm(np.diff(p,axis=0),axis=1)/0.05
    r.append((np.sqrt((v**2).mean()), np.sqrt((np.linalg.norm(p,axis=1)**2).mean())))
r=np.array(r)
print('$s', len(r), *(np.round(r.mean(0),3) if len(r) else [0,0]))
PY
  touch $X/screen_done/$s
  find /dev/shm/proxy/scratch/assets -type f -mmin +5 -delete 2>/dev/null
done < $X/hssd_list.txt
echo "SCREEN DONE $part" | tee -a $X/logs/screen_end.txt
