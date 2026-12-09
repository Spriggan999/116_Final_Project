#!/usr/bin/env bash
# bld.sh host|wasm NAME "EXTRA" -> /tmp/learned-<uid>/bin/ex_NAME or explore/src/NAME.wasm. Base = D + DKF k1 (all components).
cd /var/tmp/realism-94445/explore/src
X="-DDUP_ON=4 -DDUP_RS=32 -DDUP_HOLD=1 -DMOV_ON=1 -DMOV_DSIG=2.0 -DMOV_T=100 -DMOV_Z0=4.5 -DMOV_V2=1.0 -DDPF_AP_FAR=4 -DDPF_AP_LO=0.05 -DMAP_NCC_FAST=1 -DMAH_PRED=2 -DMAH_PRED_RTRIG=6.0f -DRF_OS_ON=1 -DSF_V_ON=1 -DSF_V_SIG=0.5 -DSF_V_MAG=1.5 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3"
S3="-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2"; O="-DOUT_SCALE=1.01 $X $3"
ENS_DUP=1 HOSTRUN=/var/tmp/realism-94445/vreal/host_run_p.cpp ./build_k.sh $1 $2 "$S3 $O" "$S3 -DMAX_FEATS=40 $O" "$S3 -DSIG_PX=0.8 $O" "$S3 -DWIN=13 $O" "$S3 -DDPF_Z0=2.6 $O" > /var/tmp/realism-94445/explore/logs/build_$2.log 2>&1
echo "build $2 exit $?"
