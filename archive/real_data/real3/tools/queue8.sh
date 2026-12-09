#!/usr/bin/env bash
# real3 v8 render queue: bash queue8.sh dev|test  (resumable; scenes and feeds skipped if present)
# scenes: scenegen8.py (warehouse8) / forest_ig6.py (forest8); motion: tier v8m + v8 autopilot (tracking_v8.h), no wind;
# per scene the autopilot knobs are drawn from a seeded generator (logged to logs/knobs8.txt).
source /var/tmp/realism-94445/real3/tools/render8.sh
P=/var/tmp/novel-approaches-94445/private; S8=/var/tmp/realism-94445/scenes8
export GEN_CAMERA=v8 GEN_FOV=85 GEN_FOVR=25 GEN_GYRO_NOISE=0.5 GEN_WIND=0
DURS=(60 90 75 90)
scene() { local seed=$1 gen=$2 name=$3; local f=$S8/$name-$seed-000.glb
  [ -f $f ] || (cd $P && timeout 1800 $PY $gen $S8 --count 1 --seed $seed > /dev/null 2>&1); echo $f; }
knobs() { $PY -c "
import numpy as np, sys; r = np.random.default_rng(880000 + int(sys.argv[1])); u = lambda a, b: round(float(r.uniform(a, b)), 3)
print(f'V8_YAW_FREE=1 V8_YAW_SEG={u(0.8, 1.6)} V8_YAW_HOLD={u(6, 14)} V8_YAW_JIT={u(0.01, 0.03)} V8_WEAVE_FLO=0.15 V8_WEAVE_FHI=0.6 '
      f'V8_WEAVE_XY={u(0.03, 0.06)} V8_WEAVE_Z={u(0.01, 0.025)} V8_STOP_P={u(0.2, 0.45)} V8_STOP_LO=1.5 V8_STOP_HI=4 V8_PACE_MOD={u(0.2, 0.5)} V8_VAR=0.6')" $1; }
run() { local set=$1 seed=$2 i=$3 gen=$4 name=$5; local f=$(scene $seed $gen $name)
  [ -f $f ] || { echo "SCENE FAILED $f"; return; }
  local k=$(knobs $seed); echo "$set $name-$seed $k" >> /var/tmp/realism-94445/real3/logs/knobs8.txt
  env $k GEN_DUR=${DURS[$((i%4))]} bash -c "source /var/tmp/realism-94445/real3/tools/render8.sh; export GEN_CAMERA=v8 GEN_FOV=85 GEN_FOVR=25 GEN_GYRO_NOISE=0.5 GEN_WIND=0; one $set $f v8m v8 $((70000+seed)) 2 CONNECTION_DISTANCE=4.0"; }
case $1 in
 dev)  i=0; for s in 811 821 812 822 813 823 814 824; do
         if [ $((s/10%2)) -eq 1 ]; then run v8c-dev $s $i scenegen8.py warehouse8; else run v8c-dev $s $i forest_ig6.py forest8; fi; i=$((i+1)); done ;;
 test) i=1; for s in 831 841 832 842 833 843 834 844; do
         if [ $((s/10%2)) -eq 1 ]; then run v8c-test $s $i scenegen8.py warehouse8; else run v8c-test $s $i forest_ig6.py forest8; fi; i=$((i+1)); done ;;
esac
echo "QUEUE8 $1 DONE $(date +%T)"
