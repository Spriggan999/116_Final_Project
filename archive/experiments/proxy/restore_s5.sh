#!/usr/bin/env bash
# Restore s5 feeds into /dev/shm/proxy/feeds from the zstd store /tmp/proxy-94445/store (tmpfs: survives logout, not reboot).
# If the store is gone (reboot), re-render: the generators are deterministic per seed and resumable once done/ markers are cleared:
#   rm -f done/s5-*  then relaunch.sh (render jobs skip nothing and rebuild feeds + store).
ST=/tmp/proxy-94445/store; FD=/dev/shm/proxy/feeds
[ -d $ST ] || { echo "store missing: re-render (see header)"; exit 1; }
for d in $ST/*/*/; do set=$(basename $(dirname $d)); n=$(basename $d); o=$FD/$set/$n; [ -f $o/frames.g8 ] && continue
  mkdir -p $o && cp $d/config.json $d/frame_times.f64 $d/gt.f64 $d/imu.f64 $d/shape.txt $o/ && zstd -q -d -f $d/frames.g8.zst -o $o/frames.g8; done
for s in $(ls $FD); do echo "$s $(ls $FD/$s | wc -l)"; done
