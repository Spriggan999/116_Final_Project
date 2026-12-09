#!/usr/bin/env bash
# build_final.sh wasm|host NAME "COMPONENTS" "EXTRA"
#   5-member vins ensemble (members: base, MAX_FEATS=40, SIG_PX=0.8, WIN=13, DPF_Z0=2.6) with optional components.
#   COMPONENTS: subset of "DUP MOV FAR FC MP OS SFV"; EXTRA: more -D flags for every member.
#   vins+5: ./build_final.sh wasm vins_plus5 "DUP MOV FAR FC MP OS SFV"
#   vins+6: ./build_final.sh wasm vins_plus6 "DUP MOV FAR FC MP OS SFV" "-DMP_GATE=1"
#   vins+7: ./build_final.sh wasm vins_plus7 "DUP MOV FAR FC OS SFV" "-DMAH_PRED=2 -DMAH_PRED_RTRIG=3.0f"
cd "$(dirname "$0")"
declare -A C=( [DUP]="-DDUP_ON=4 -DDUP_RS=32 -DDUP_HOLD=1" [MOV]="-DMOV_ON=1 -DMOV_DSIG=2.0 -DMOV_T=100 -DMOV_Z0=4.5 -DMOV_V2=1.0"
  [FAR]="-DDPF_AP_FAR=4 -DDPF_AP_LO=0.05" [FC]="-DMAP_NCC_FAST=1" [MP]="-DMAH_PRED=2 -DMAH_PRED_RTRIG=6.0f" [OS]="-DRF_OS_ON=1"
  [SFV]="-DSF_V_ON=1 -DSF_V_SIG=0.5 -DSF_V_MAG=1.5" )
X=""; ED=0; for c in $3; do X="$X ${C[$c]}"; [ $c = DUP ] && ED=1; done
S3="-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2"; O="-DOUT_SCALE=1.01 $X $4"
ENS_DUP=$ED ./build_k.sh $1 $2 "$S3 $O" "$S3 -DMAX_FEATS=40 $O" "$S3 -DSIG_PX=0.8 $O" "$S3 -DWIN=13 $O" "$S3 -DDPF_Z0=2.6 $O"
