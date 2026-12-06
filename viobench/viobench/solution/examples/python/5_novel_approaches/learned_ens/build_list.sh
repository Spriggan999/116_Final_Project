#!/usr/bin/env bash
# build_list.sh host|wasm K NAME : ensemble of the first K members of the fixed member list below
#   (learned_lin_e2/e3/e4/e6.wasm = K 2/3/4/6). Every member = learned_lin_s3_rb configuration + its own change.
set -e
cd "$(dirname "$0")"
M=("" "-DSPEED_DEPTH=8.0" "-DMIN_EIG=8.0 -DTRK_MIN_DIST=8.0" "-DGRID_X=14 -DGRID_Y=10 -DSPEED_DEPTH=5.0"
   "-DPAR_SPEED_REL=0.4 -DSPEED_DEPTH=5.0" "-DGRID_X=12 -DGRID_Y=9")
args=(); for ((i=0;i<$2;i++)); do args+=("${M[$i]}"); done
./build_ens.sh $1 $3 "${args[@]}"
