#!/usr/bin/env bash
# bld2.sh host|wasm NAME "COMMON" "M0" "M1" "M2" "M3" "M4": like bld.sh but with per-member extra flags
cd /var/tmp/realism-94445/splatmap/src
S3="-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2"; O="-DOUT_SCALE=1.01 -DDUP_ON=4 -DDUP_RS=32 -DDUP_HOLD=1 $3"
HOSTRUN=/var/tmp/realism-94445/vreal/host_run_p.cpp ./build_k.sh $1 $2 "$S3 $O $4" "$S3 -DMAX_FEATS=40 $O $5" "$S3 -DSIG_PX=0.8 $O $6" "$S3 -DWIN=13 $O $7" "$S3 -DDPF_Z0=2.6 $O $8" > /var/tmp/realism-94445/splatmap/logs/build_$2.log 2>&1
