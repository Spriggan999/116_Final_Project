#!/usr/bin/env bash
# bld.sh host|wasm NAME "EXTRA FLAGS for every member"   (5 e5_k members + OUT_SCALE 1.01 + EXTRA); host binaries use host_run_p.cpp
cd /home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/vins_real
S3="-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2"; O="-DOUT_SCALE=1.01 $3"
HOSTRUN=/var/tmp/realism-94445/vreal/host_run_p.cpp ./build_k.sh $1 $2 "$S3 $O" "$S3 -DMAX_FEATS=40 $O" "$S3 -DSIG_PX=0.8 $O" "$S3 -DWIN=13 $O" "$S3 -DDPF_Z0=2.6 $O" > /dev/null 2>&1
