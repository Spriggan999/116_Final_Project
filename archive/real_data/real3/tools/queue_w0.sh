#!/usr/bin/env bash
# wind ablation: same scenes/seeds/tiers/yaw/durations as v7c-dev (first 4 scenes), GEN_WIND=0 -> feeds/v7w0-dev
source /var/tmp/realism-94445/real3/tools/render7.sh
S7=/var/tmp/realism-94445/scenes7
export GEN_CAMERA=v7 GEN_FOV=85 GEN_FOVR=25 GEN_GYRO_NOISE=0.5 GEN_WIND=0
YAWS=("3.14159,0" "1.5708,0" "3.14159,0" "0,0.25"); TIERS=(realw realfastw realfastw realw); DURS=(60 90 45 120)
i=0; for s in 711 721 712 722; do k=$([ $((s/10%2)) -eq 1 ] && echo warehouse7 || echo forest7)
  GEN_DUR=${DURS[$((i%4))]} one v7w0-dev $S7/$k-$s-000.glb ${TIERS[$((i%4))]} ${YAWS[$(((i+i/4)%4))]} $((70000+s)) 2 "CONNECTION_DISTANCE=12.0"; i=$((i+1)); done
echo "QUEUE w0 DONE $(date +%T)"
