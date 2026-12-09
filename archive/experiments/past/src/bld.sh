#!/usr/bin/env bash
# bld.sh host|wasm NAME "EXTRA FLAGS for every member"  (5 e5_k members + OUT_SCALE 1.01 + EXTRA) -> /tmp/learned-<uid>/bin/host_past_NAME or ./NAME.wasm
cd /var/tmp/realism-94445/past/src
S3="-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2"; O="-DOUT_SCALE=1.01 $3"
./build_k.sh $1 $2 "$S3 $O" "$S3 -DMAX_FEATS=40 $O" "$S3 -DSIG_PX=0.8 $O" "$S3 -DWIN=13 $O" "$S3 -DDPF_Z0=2.6 $O" > /tmp/past-$(id -u)-bld-$2.log 2>&1 || { echo "build $2 failed"; tail -5 /tmp/past-$(id -u)-bld-$2.log; exit 1; }
