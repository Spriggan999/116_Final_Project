#!/usr/bin/env bash
# bld.sh host|wasm NAME "EXTRA FLAGS for every member" -> /tmp/learned-94445/bin/host_rf_to_NAME (host) / src/to_NAME.wasm
# base = vins_hi_e5_k_os101_dup_mov_far4_fc1: 5 e5_k members + OUT_SCALE 1.01 + dup + mov + far4 + MAP_NCC_FAST, ENS_DUP=1
cd /var/tmp/realism-94445/takeoff/src
S3="-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2"
O="-DOUT_SCALE=1.01 -DDUP_ON=4 -DDUP_RS=32 -DDUP_HOLD=1 -DMOV_ON=1 -DMOV_DSIG=2.0 -DMOV_T=100 -DMOV_Z0=4.5 -DMOV_V2=1.0 -DDPF_AP_FAR=4 -DDPF_AP_LO=0.05 -DMAP_NCC_FAST=1 $3"
ENS_DUP=1 HOSTRUN=/var/tmp/realism-94445/vreal/host_run_p.cpp ./build_k.sh $1 to_$2 "$S3 $O" "$S3 -DMAX_FEATS=40 $O" "$S3 -DSIG_PX=0.8 $O" "$S3 -DWIN=13 $O" "$S3 -DDPF_Z0=2.6 $O" > /var/tmp/realism-94445/takeoff/logs/build_$2.log 2>&1
