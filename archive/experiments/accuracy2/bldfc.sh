#!/usr/bin/env bash
# bld.sh host|wasm NAME "EXTRA FLAGS for every member"  (os101 = 5 e5_k members + OUT_SCALE 1.01; dup flags included) -> host_rf_NAME / src/NAME.wasm
cd /var/tmp/realism-94445/accuracy2/srcfc
S3="-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2"; O="-DOUT_SCALE=1.01 -DDUP_ON=4 -DDUP_RS=32 -DDUP_HOLD=1 $3"
HOSTRUN=/var/tmp/realism-94445/vreal/host_run_p.cpp ./build_k.sh $1 $2 "$S3 $O" "$S3 -DMAX_FEATS=40 $O" "$S3 -DSIG_PX=0.8 $O" "$S3 -DWIN=13 $O" "$S3 -DDPF_Z0=2.6 $O" > /var/tmp/realism-94445/accuracy2/logs/build_$2.log 2>&1
