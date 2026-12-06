#!/usr/bin/env bash
# build_bo.sh host|wasm e5|bo|bopix NAME : vins_hi_e5's 5 members (same order as vins_hi/build_list.sh) with
#   e5    : unchanged (reproduces vins_hi_e5)
#   bo    : + the vins_bo GP-optimised flags (FLAGS_fast_bo) in every member
#   bopix : + the same flags without SIG_ACC (SIG_ACC stays at its default 0.28)
# Flag order per member: S3, BO set, member's own change (a later -D overrides an earlier one, so member 3 keeps SIG_PX 0.8).
set -e
cd "$(dirname "$0")"
S3="-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2"
BO="-DSIG_PX=0.45 -DHUBER=0.57 -DOUT_PX=1.8 -DSIG_ACC=0.18 -DSIG_GYR=0.068 -DBIAS_FLOOR_G=0.0011 -DBIAS_FLOOR_A=0.0052 -DDPF_SIG=1.93 -DDPF_ADAPT=8"
BOPIX="-DSIG_PX=0.45 -DHUBER=0.57 -DOUT_PX=1.8 -DSIG_GYR=0.068 -DBIAS_FLOOR_G=0.0011 -DBIAS_FLOOR_A=0.0052 -DDPF_SIG=1.93 -DDPF_ADAPT=8"
case $2 in e5) X="";; bo) X="$BO";; bopix) X="$BOPIX";; *) echo "variant e5|bo|bopix"; exit 1;; esac
M=("" "-DMAX_FEATS=40" "-DSIG_PX=0.8" "-DWIN=13" "-DDPF_Z0=2.6")
args=(); for ((i=0;i<5;i++)); do args+=("$S3 $X ${M[$i]}"); done
for a in "${args[@]}"; do echo "member: $a"; done
./build_ens.sh $1 $3 "${args[@]}"
