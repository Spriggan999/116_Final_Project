#!/usr/bin/env bash
# new IMU layer on an existing sensor-layer set: frames/config hardlinked or copied from OLD (image effects unchanged),
# imu.f64 + sensor7.json from the current sensor7.py.   bash reimu.sh CLEAN_SET OLD_SET NEW_SET [EFFECTS] [SEED]
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python; R=/var/tmp/realism-94445/real3
src=$1 old=$2 new=$3 eff=${4:-all} seed=${5:-7}; mkdir -p $R/feeds/$new /dev/shm/real3-reimu
one() { n=$1; o=$R/feeds/$new/$n; [ -f $o/frames.g8 ] && return; t=/dev/shm/real3-reimu/$new-$n
  $PY $R/tools/sensor7.py $R/feeds/$src/$n $t --effects $eff --seed $seed > /dev/null || { echo "fail $n"; return; }
  cmp -s $t/frames.g8 $R/feeds/$old/$n/frames.g8 || echo "WARN frames differ $n"
  cmp -s $t/config.json $R/feeds/$old/$n/config.json || echo "WARN config differs $n"
  mkdir -p $o.tmp; cp $t/imu.f64 $t/sensor7.json $t/config.json $o.tmp/; for f in gt.f64 frame_times.f64 shape.txt; do cp $R/feeds/$old/$n/$f $o.tmp/; done
  ln -f $R/feeds/$old/$n/frames.g8 $o.tmp/frames.g8; rm -rf $t; mv $o.tmp $o; }
export -f one; export PY R src old new eff seed
ls $R/feeds/$src | grep -v '\.tmp$' | xargs -P 4 -I{} bash -c 'one {}'
ln -sfn $R/feeds/$new /tmp/learned-94445/feeds/r3-$new; echo "reimu $new: $(ls $R/feeds/$new | wc -l)"
