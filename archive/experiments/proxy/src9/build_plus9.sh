#!/usr/bin/env bash
# build_plus9.sh wasm|host NAME : vins+5 (all components) plus four members that trust the accelerometer more
#   (SIG_ACC 0.15 / 0.2 instead of 0.28; two of them with a looser depth prior or a deeper prior centre), positions fused with a
#   trimmed mean (per coordinate the lowest and the highest member are dropped; ENS_TRIM in make_ens.py).
cd "$(dirname "$0")"; E="$3"
X="-DDUP_ON=4 -DDUP_RS=32 -DDUP_HOLD=1 -DMOV_ON=1 -DMOV_DSIG=2.0 -DMOV_T=100 -DMOV_Z0=4.5 -DMOV_V2=1.0 -DDPF_AP_FAR=4 -DDPF_AP_LO=0.05 -DMAP_NCC_FAST=1 -DMAH_PRED=2 -DMAH_PRED_RTRIG=6.0f -DRF_OS_ON=1 -DSF_V_ON=1 -DSF_V_SIG=0.5 -DSF_V_MAG=1.5"
D="-DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2"; S3="-DDPF_SIG=2.0 $D"; O="-DOUT_SCALE=1.01 $X $E"
ENS_DUP=1 ENS_TRIM=1 ENS_MEM=134217728 ./build_k.sh $1 $2 "$S3 $O" "$S3 -DMAX_FEATS=40 $O" "$S3 -DSIG_PX=0.8 $O" "$S3 -DWIN=13 $O" "$S3 -DDPF_Z0=2.6 $O" \
  "$S3 -DSIG_ACC=0.15 $O" "$S3 -DSIG_ACC=0.2 $O" "-DDPF_SIG=3.0 $D -DSIG_ACC=0.15 $O" "$S3 -DSIG_ACC=0.15 -DDPF_Z0=2.6 $O"
