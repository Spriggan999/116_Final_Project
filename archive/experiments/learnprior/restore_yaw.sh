#!/usr/bin/env bash
# restore rendered yaw feeds into /dev/shm after a session wipe, and the symlinks in /tmp/learned-94445/feeds
L=/var/tmp/realism-94445/learnprior; S=/dev/shm/learnprior-94445/feeds
for d in $L/yawstore/*/*; do set=$(basename $(dirname $d)); n=$(basename $d); o=$S/$set/$n; [ -f $o/frames.g8 ] && continue
  mkdir -p $o; cp $d/config.json $d/frame_times.f64 $d/gt.f64 $d/imu.f64 $d/shape.txt $o/ && zstd -q -d -f $d/frames.g8.zst -o $o/frames.g8; done
for set in yaw-dev yaw-test; do mkdir -p $S/$set; ln -sfn $S/$set /tmp/learned-94445/feeds/$set; done
echo restored
