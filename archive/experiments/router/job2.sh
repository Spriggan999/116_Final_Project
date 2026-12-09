#!/bin/bash
cd /var/tmp/realism-94445/router
export EXTRA="-DPIPE_T0=60 -DPIPE_K0=0.9"
./build_pool.sh wasm r5_flf_t60 flf flff40 flfsig08 flfwin13 flfdz26
./build_pool.sh wasm r5_f13_t60 f13 f13f40 f13sig08 f13win13 f13dz26
until ! tmux -L persistent ls 2>/dev/null | grep -q vr_sb5; do sleep 5; done
./sb.sh r5_flf_t60 3; ./sb.sh r5_f13_t60 3
