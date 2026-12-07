#!/usr/bin/env bash
# build_gated.sh [gG1R2|gF2|g3rd|g4th|all] -> ./<build name>.wasm
# Rig-gated 9-member ensembles: members 0-4 run only on ideal-sim rigs (T_cam_imu translation == 0), members 5-8 only on
# calibrated real rigs (ENS_GATE in make_ens.py). Inactive members cost no fuel. Real side = e4x0+k1 (vins+7) members exactly.
# All built with -mllvm -inline-threshold=5000 (fuel only; outputs bit-identical to the default build).
set -e
cd "$(dirname "$0")"
B="-DMOV_ON=1 -DMOV_DSIG=2.0 -DMOV_T=100 -DMOV_Z0=4.5 -DMOV_V2=1.0 -DDPF_AP_FAR=4 -DDPF_AP_LO=0.05 -DMAP_NCC_FAST=1"
S3="-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2"
DX="-DMAH_PRED=2 -DMAH_PRED_RTRIG=6.0f -DRF_OS_ON=1 -DSF_V_ON=1 -DSF_V_SIG=0.5 -DSF_V_MAG=1.5"
O="-DOUT_SCALE=1.01 -DDUP_ON=4 -DDUP_RS=32 -DDUP_HOLD=1 $B $DX"
K="-DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3"          # k1: depth-prior centre as a scalar Kalman state
# sim-side member sets (base, mf40, spx, w13, z26)
D5=("" "-DMAX_FEATS=40" "-DSIG_PX=0.8" "-DWIN=13" "-DDPF_Z0=2.6")                       # vins+5 members
M16=("-DMAX_FEATS=48 -DPIPE_CAP=1.265e6 $K" "-DMAX_FEATS=56 -DPIPE_CAP=1.275e6 $K" "-DSIG_PX=0.8 -DMAX_FEATS=48 -DPIPE_CAP=1.265e6 $K"
     "-DWIN=13 -DMAX_FEATS=48 -DPIPE_CAP=1.235e6 $K" "-DDPF_Z0=2.6 -DMAX_FEATS=48 -DPIPE_CAP=1.265e6 $K")   # G1: +16 tracks, k1
X3=("${M16[0]}" "-DMAX_FEATS=40 $K" "${M16[2]}" "${M16[3]}" "${M16[4]}")                # mix x10111
X4=("${M16[0]}" "-DMAX_FEATS=40 $K" "${M16[2]}" "-DWIN=13 $K" "${M16[4]}")              # mix x10101
# real-side members (e4x0+k1 = vins+7)
E4=("-DMAX_FEATS=40 $K" "-DSIG_PX=0.8 $K" "-DWIN=13 $K" "-DDPF_Z0=2.6 $K")
export ENS_DUP=1 ENS_GATE=s,s,s,s,s,r,r,r,r ENS_MEM=268435456 XFL="-mllvm -inline-threshold=5000"
one() { local n=$1; shift; local a=(); for m in "$@"; do a+=("$S3 $m $O"); done; ./build_k.sh wasm $n "${a[@]}" > build_$n.log 2>&1; echo "built $n.wasm"; }
case ${1:-all} in
  gG1R2) one gG1Ri5 "${M16[@]}" "${E4[@]}" ;;
  gF2)   one gFi5   "${D5[@]}"  "${E4[@]}" ;;
  g3rd)  one g3rd   "${X3[@]}"  "${E4[@]}" ;;
  g4th)  one g4th   "${X4[@]}"  "${E4[@]}" ;;
  all)   $0 gG1R2 & $0 gF2 & $0 g3rd & $0 g4th & wait ;;
esac
