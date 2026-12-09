#!/usr/bin/env bash
# bld_bo.sh host|wasm NAME "EXTRA": e5_k_os101 members with the vins_hibo V1 (BO) noise flags: S3 + BO + member change + OUT_SCALE + EXTRA
cd /var/tmp/realism-94445/past/src
S3="-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2"
BO="-DSIG_PX=0.45 -DHUBER=0.57 -DOUT_PX=1.8 -DSIG_ACC=0.18 -DSIG_GYR=0.068 -DBIAS_FLOOR_G=0.0011 -DBIAS_FLOOR_A=0.0052 -DDPF_SIG=1.93 -DDPF_ADAPT=8"
O="-DOUT_SCALE=1.01 $3"
./build_k.sh $1 $2 "$S3 $BO $O" "$S3 $BO -DMAX_FEATS=40 $O" "$S3 $BO -DSIG_PX=0.8 $O" "$S3 $BO -DWIN=13 $O" "$S3 $BO -DDPF_Z0=2.6 $O" > /tmp/past-$(id -u)-bld-$2.log 2>&1 || { echo "build $2 failed"; tail -5 /tmp/past-$(id -u)-bld-$2.log; exit 1; }
