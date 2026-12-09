#!/usr/bin/env bash
# IMU-only ablation sets (frames hardlinked to the clean source):  bash abl_imu.sh SRC DST EFFECTS [SEED]
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python; R=/var/tmp/realism-94445/real3
src=$1 dst=$2 eff=$3 seed=${4:-7}; mkdir -p $R/feeds/$dst
one() { n=$1; o=$R/feeds/$dst/$n; [ -f $o/frames.g8 ] && return
  $PY $R/tools/sensor7.py $R/feeds/$src/$n $o --effects $eff --seed $seed > /dev/null && cmp -s $o/frames.g8 $R/feeds/$src/$n/frames.g8 && ln -f $R/feeds/$src/$n/frames.g8 $o/frames.g8 || echo "frames differ/failed $n"; }
export -f one; export PY R src dst eff seed
ls $R/feeds/$src | grep -v '\.tmp$' | xargs -P 4 -I{} bash -c 'one {}'
ln -sfn $R/feeds/$dst /tmp/learned-94445/feeds/r3-$dst; echo "applied $eff: $(ls $R/feeds/$dst | wc -l)"
