#!/usr/bin/env bash
# v8 sensor layer (sensor7 v2 + blur 0.55-0.85 px) on a clean set, freeing the clean frames as it goes (disk):
#   bash apply8.sh SRC DST [--keep]   ; the clean set keeps imu/gt/config (stats) and frames are deleted unless --keep
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python; R=/var/tmp/realism-94445/real3
src=$1 dst=$2 keep=$3; mkdir -p $R/feeds/$dst; export S7_OPT_RANGE=0.55,0.85
for d in $R/feeds/$src/*/; do n=$(basename $d); case $n in *.tmp) continue;; esac
  [ -f $R/feeds/$dst/$n/frames.g8 ] || $PY $R/tools/sensor7.py $d $R/feeds/$dst/$n --effects all --seed 7 > /dev/null || { echo "fail $n"; continue; }
  [ "$keep" = "--keep" ] || rm -f $d/frames.g8
done
ln -sfn $R/feeds/$dst /tmp/learned-94445/feeds/r3-$dst; echo "applied v8 layer $src -> $dst: $(ls $R/feeds/$dst | wc -l)"
