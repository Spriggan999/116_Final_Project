#!/usr/bin/env bash
# bld.sh host|wasm NAME "COMPONENTS" "EXTRA" -> /tmp/learned-<uid>/bin/g2_NAME or src/NAME.wasm
# COMPONENTS: subset of "DUP MOV FAR FC MP OS SFV" (D = all; vin+4 = none). EXTRA = more flags for every member.
cd /var/tmp/realism-94445/oracle2/srcD
declare -A C=( [DUP]="-DDUP_ON=4 -DDUP_RS=32 -DDUP_HOLD=1" [MOV]="-DMOV_ON=1 -DMOV_DSIG=2.0 -DMOV_T=100 -DMOV_Z0=4.5 -DMOV_V2=1.0"
  [FAR]="-DDPF_AP_FAR=4 -DDPF_AP_LO=0.05" [FC]="-DMAP_NCC_FAST=1" [MP]="-DMAH_PRED=2 -DMAH_PRED_RTRIG=6.0f" [OS]="-DRF_OS_ON=1"
  [SFV]="-DSF_V_ON=1 -DSF_V_SIG=0.5 -DSF_V_MAG=1.5" )
X=""; ED=0; for c in $3; do X="$X ${C[$c]}"; [ $c = DUP ] && ED=1; done
S3="-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2"; O="-DOUT_SCALE=1.01 $X $4"
ENS_DUP=$ED HOSTRUN=/var/tmp/realism-94445/vreal/host_run_p.cpp ./build_k.sh $1 $2 "$S3 $O" "$S3 -DMAX_FEATS=40 $O" "$S3 -DSIG_PX=0.8 $O" "$S3 -DWIN=13 $O" "$S3 -DDPF_Z0=2.6 $O" > /var/tmp/realism-94445/oracle2/logs/build_$2.log 2>&1
echo "build $2 exit $?"
