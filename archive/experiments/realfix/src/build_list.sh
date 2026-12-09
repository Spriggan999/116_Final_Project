#!/usr/bin/env bash
# build_list.sh host|wasm K NAME : ensemble of the first K members of the fixed member list below
#   (vins_hi_e3/e5/e10.wasm = K 3/5/10).  Every member = depth-prior settings S3 + build_host.sh's pipeline flags + its own change.
set -e
cd "$(dirname "$0")"
S3="-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2"
M=("" "-DMAX_FEATS=40" "-DSIG_PX=0.8" "-DWIN=13" "-DDPF_Z0=2.6" "-DDPF_SIG=2.4" "-DPIPE_CAP=1.45e6" "-DKF_PAR=0.025"
   "-DOUT_PX=1.8" "-DPIPE_CAP=1.70e6" "-DPIPE_CAP=1.60e6" "-DVPRIOR_SIG=4.0" "-DPIPE_CAP=1.50e6" "-DPIPE_CAP=1.40e6"
   "-DMAX_FEATS=28" "-DGRID_X=10 -DGRID_Y=7")
args=(); for ((i=0;i<$2;i++)); do args+=("$S3 ${M[$i]}"); done
./build_ens.sh $1 $3 "${args[@]}"
