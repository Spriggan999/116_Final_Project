#!/usr/bin/env bash
# bens.sh host|wasm NAME RTRIG "member flags 1" "member flags 2" ... -> D-pipeline ensemble (startfix bld.sh flags) with MAH_PRED_RTRIG=RTRIG
cd /var/tmp/realism-94445/final/src
k=$1; n=$2; rt=$3; shift 3
B="-DMOV_ON=1 -DMOV_DSIG=2.0 -DMOV_T=100 -DMOV_Z0=4.5 -DMOV_V2=1.0 -DDPF_AP_FAR=4 -DDPF_AP_LO=0.05 -DMAP_NCC_FAST=1"
S3="-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2"
DX="-DMAH_PRED=2 -DMAH_PRED_RTRIG=$rt -DRF_OS_ON=1 -DSF_V_ON=1 -DSF_V_SIG=0.5 -DSF_V_MAG=1.5"
O="-DOUT_SCALE=1.01 -DDUP_ON=4 -DDUP_RS=32 -DDUP_HOLD=1 $B $DX"
args=(); for m in "$@"; do args+=("$S3 $m $O"); done
ENS_DUP=1 HOSTRUN=/var/tmp/realism-94445/vreal/host_run_p.cpp ./build_k.sh $k $n "${args[@]}" > /var/tmp/realism-94445/final/logs/build_$n.log 2>&1
echo "build $n exit $?"
