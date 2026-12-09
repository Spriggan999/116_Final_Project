#!/usr/bin/env bash
# apply the v7 sensor layer to every feed of a set:  bash apply7.sh SRC_SET DST_SET [EFFECTS] [SEED]
# sets live in real3/feeds/<set>; each is linked as /tmp/learned-94445/feeds/r3-<set> for pe.py / evalreal.py
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python; R=/var/tmp/realism-94445/real3
src=$1 dst=$2 eff=${3:-all} seed=${4:-7}
mkdir -p $R/feeds/$dst
ls -d $R/feeds/$src/*/ | grep -v '\.tmp/$' | xargs -P 6 -I{} sh -c 'n=$(basename {}); [ -f '$R'/feeds/'$dst'/$n/frames.g8 ] || '$PY' '$R'/tools/sensor7.py {} '$R'/feeds/'$dst'/$n --effects '$eff' --seed '$seed' > /dev/null'
for s in $src $dst; do ln -sfn $R/feeds/$s /tmp/learned-94445/feeds/r3-$s; done
echo "applied $eff to $src -> $dst: $(ls $R/feeds/$dst | wc -l) feeds"
