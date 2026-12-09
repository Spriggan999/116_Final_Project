#!/usr/bin/env bash
for s in $(ls /var/tmp/vit-94445/s3store); do
  for d in /var/tmp/vit-94445/s3store/$s/*/; do
    n=$(basename $d); o=/dev/shm/s3/feeds/$s/$n; [ -f $o/frames.g8 ] && continue
    mkdir -p $o && cp $d/config.json $d/frame_times.f64 $d/gt.f64 $d/imu.f64 $d/shape.txt $o/ && zstd -q -d -f $d/frames.g8.zst -o $o/frames.g8
  done
  ln -sfn /dev/shm/s3/feeds/$s /tmp/learned-94445/feeds/$s; echo "$s $(ls /dev/shm/s3/feeds/$s | wc -l)"
done
