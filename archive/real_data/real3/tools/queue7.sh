#!/usr/bin/env bash
# real3 v7 render queue: bash queue7.sh dev|test|v6b   (resumable: scenes skipped if present, flights skipped if feeds exist)
source /var/tmp/realism-94445/real3/tools/render7.sh
P=/var/tmp/novel-approaches-94445/private; S7=/var/tmp/realism-94445/scenes7; S6=/var/tmp/realism-94445/real3/scenes_v6b
export GEN_CAMERA=v7 GEN_FOV=85 GEN_FOVR=25 GEN_GYRO_NOISE=0.5 GEN_WIND=0.8
YAWS=("3.14159,0" "1.5708,0" "3.14159,0" "0,0.25"); TIERS=(realw realfastw realfastw realw); DURS=(60 90 45 120)
scene() { local kind=$1 seed=$2 dir=$3 gen=$4 name=$5; local f=$dir/$name-$seed-000.glb
  [ -f $f ] || (cd $P && timeout 1800 $PY $gen $dir --count 1 --seed $seed > /dev/null 2>&1); echo $f; }
run() { local set=$1 kind=$2 seed=$3 i=$4 dir=$5 gen=$6 name=$7; local f=$(scene $kind $seed $dir $gen $name)
  [ -f $f ] || { echo "SCENE FAILED $f"; return; }
  GEN_DUR=${DURS[$((i%4))]} one $set $f ${TIERS[$((i%4))]} ${YAWS[$(((i+i/4)%4))]} $((70000+seed)) 2 "CONNECTION_DISTANCE=12.0"; }
case $1 in
 dev)  i=0; for s in 711 721 712 722 713 723 714 724; do k=$([ $((s/10%2)) -eq 1 ] && echo warehouse || echo forest)
         if [ $k = warehouse ]; then run v7c-dev warehouse $s $i $S7 scenegen7.py warehouse7; else run v7c-dev forest $s $i $S7 forest_ig5.py forest7; fi; i=$((i+1)); done ;;
 test) i=1; for s in 731 741 732 742 733 743 734 744; do k=$([ $((s/10%2)) -eq 1 ] && echo warehouse || echo forest)
         if [ $k = warehouse ]; then run v7c-test warehouse $s $i $S7 scenegen7.py warehouse7; else run v7c-test forest $s $i $S7 forest_ig5.py forest7; fi; i=$((i+1)); done ;;
 v6b)  mkdir -p $S6; i=0; for s in 711 721 712 722; do k=$([ $((s/10%2)) -eq 1 ] && echo warehouse || echo forest)
         if [ $k = warehouse ]; then run v6b-dev warehouse $s $i $S6 scenegen6.py warehouse6; else run v6b-dev forest $s $i $S6 forest_ig4.py forest6; fi; i=$((i+1)); done ;;
esac
echo "QUEUE $1 DONE $(date +%T)"
