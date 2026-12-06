#!/usr/bin/env bash
# build_router.sh host|wasm FAMILY NAME : 5-member mean ensemble of one member family (vins_router builds)
#   FAMILY s3  = vins_hi_e5's members (x155 cost model, PIPE_CAP 1.55e6)
#          flf = refitted cost model (vins_fast_s3_lf flags), PIPE_CAP 1.55e6
#          f13 = refitted cost model, PIPE_CAP 1.3e6 PIPE_MAX 5      (vins_router_f13.wasm)
#          f11 = refitted cost model, PIPE_CAP 1.1e6 PIPE_MAX 5      (vins_router_f11.wasm)
#   members: base, MAX_FEATS 40, SIG_PX 0.8, WIN 13, DPF_Z0 2.6 (= vins_hi's first five); lf families add PIPE_T0=60 PIPE_K0=0.9.
set -e
cd "$(dirname "$0")"
S3="-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2"
LF="-DPIPE_EFIX=1 -DPIPE_VALVE=1 -DPIPE_BAL=1 -DPIPE_FXM=1 -DCU_PH0=-77747 -DCU_MID=-5270 -DCU_PHL=5816 -DCU_TRACK=3942 -DCU_CELL=906 -DCU_CFULL=10462 -DCU_SEARCH=145298 -DCU_LK=962 -DCU_LKE=2493 -DCU_TRI=476 -DCU_MSCAN=214 -DCU_F0=5663 -DCU_FM=494 -DCU_FE=1662 -DCU_FE_ON"
T0="-DPIPE_T0=60 -DPIPE_K0=0.9"
case $2 in
  s3)  B="$S3" ;;
  flf) B="$S3 $LF" ;;
  f13) B="$S3 $LF -DPIPE_CAP=1.3e6 -DPIPE_MAX=5" ;;
  f11) B="$S3 $LF -DPIPE_CAP=1.1e6 -DPIPE_MAX=5" ;;
  *) echo "unknown family $2"; exit 1 ;;
esac
[ $2 != s3 ] && E="$T0" || E=""
M=("" "-DMAX_FEATS=40" "-DSIG_PX=0.8" "-DWIN=13" "-DDPF_Z0=2.6")
args=(); for m in "${M[@]}"; do args+=("$B $m $E"); done
./build_ens.sh $1 $3 "${args[@]}"
