#!/usr/bin/env bash
# v8 ablations (4 scenes x 2 flights each):  A = v8 motion on v7 scenes (711 721 712 722, v7c-dev durations) -> feeds/a8mot
#                                            B = v7 motion on v8 scenes (811 821 812 822, v8c-dev durations) -> feeds/a8scn
source /var/tmp/realism-94445/real3/tools/render8.sh
S7=/var/tmp/realism-94445/scenes7; S8=/var/tmp/realism-94445/scenes8
knobs() { $PY -c "
import numpy as np, sys; r = np.random.default_rng(880000 + int(sys.argv[1])); u = lambda a, b: round(float(r.uniform(a, b)), 3)
print(f'V8_YAW_FREE=1 V8_YAW_SEG={u(0.8, 1.6)} V8_YAW_HOLD={u(6, 14)} V8_YAW_JIT={u(0.01, 0.03)} V8_WEAVE_FLO=0.15 V8_WEAVE_FHI=0.6 '
      f'V8_WEAVE_XY={u(0.03, 0.06)} V8_WEAVE_Z={u(0.01, 0.025)} V8_STOP_P={u(0.2, 0.45)} V8_STOP_LO=1.5 V8_STOP_HI=4 V8_PACE_MOD={u(0.2, 0.5)} V8_VAR=0.6')" $1; }
case $1 in
 A) D7=(60 90 45 120); i=0; for s in 711 721 712 722; do n=$([ $((s/10%2)) -eq 1 ] && echo warehouse7 || echo forest7)
      env $(knobs $((s+100))) GEN_DUR=${D7[$i]} bash -c "source /var/tmp/realism-94445/real3/tools/render8.sh; export GEN_CAMERA=v8 GEN_FOV=85 GEN_FOVR=25 GEN_GYRO_NOISE=0.5 GEN_WIND=0; one a8mot $S7/$n-$s-000.glb v8m v8 $((70000+s)) 2 CONNECTION_DISTANCE=4.0"; i=$((i+1)); done ;;
 B) YAWS=("3.14159,0" "1.5708,0" "3.14159,0" "0,0.25"); TIERS=(realw realfastw realfastw realw); D8=(60 90 75 90); i=0
    for s in 811 821 812 822; do n=$([ $((s/10%2)) -eq 1 ] && echo warehouse8 || echo forest8)
      GEN_DUR=${D8[$i]} bash -c "source /var/tmp/realism-94445/real3/tools/render8.sh; export GEN_CAMERA=v7 GEN_FOV=85 GEN_FOVR=25 GEN_GYRO_NOISE=0.5 GEN_WIND=0.8; one a8scn $S8/$n-$s-000.glb ${TIERS[$i]} ${YAWS[$(((i+i/4)%4))]} $((70000+s)) 2 CONNECTION_DISTANCE=12.0"; i=$((i+1)); done ;;
esac
echo "QUEUE ABL8 $1 DONE $(date +%T)"
