#!/usr/bin/env bash
# restore matched s5 sets (+old s3/yaw sets) into /dev/shm after a session wipe
ST=/tmp/proxy-94445/store; FD=/dev/shm/proxy/feeds; mkdir -p $FD
for set in s5-room s5-warehouse-m s5-forest s5-forest-y; do
  for d in $ST/$set/*/; do n=$(basename $d); o=$FD/$set/$n; [ -f $o/frames.g8 ] && continue
    mkdir -p $o && cp $d/config.json $d/frame_times.f64 $d/gt.f64 $d/imu.f64 $d/shape.txt $o/ && zstd -q -d -f $d/frames.g8.zst -o $o/frames.g8.tmp && mv $o/frames.g8.tmp $o/frames.g8; done
  echo "$set $(ls $FD/$set | wc -l)"; done
[ "$NOOLD" = 1 ] || { bash /var/tmp/vit-94445/restore_s3.sh; bash /var/tmp/realism-94445/learnprior/restore_yaw.sh; }
echo RESTORE DONE
