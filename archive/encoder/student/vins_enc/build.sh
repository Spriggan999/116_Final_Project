#!/usr/bin/env bash
# build.sh NAME "COMMON FLAGS"   host twin of the reference ensemble (five vins_hi_e5_k members, = host_vhix_vfy_os when COMMON is
# "-DOUT_SCALE=1.01") built from this folder's patched solution.cpp + host_run_enc.cpp  ->  ../bin/host_venc_NAME
set -e
cd "$(dirname "$0")"
name=$1; C=$2
S=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution
LF="-DPIPE_EFIX=1 -DPIPE_VALVE=1 -DPIPE_BAL=1 -DPIPE_FXM=1 -DCU_PH0=-77747 -DCU_MID=-5270 -DCU_PHL=5816 -DCU_TRACK=3942 -DCU_CELL=906 -DCU_CFULL=10462 -DCU_SEARCH=145298 -DCU_LK=962 -DCU_LKE=2493 -DCU_TRI=476 -DCU_MSCAN=214 -DCU_F0=5663 -DCU_FM=494 -DCU_FE=1662 -DCU_FE_ON"
T0="-DPIPE_T0=60 -DPIPE_K0=0.9"
KERN="-DSKYLINE=1 -DSKY_ORDER=2 -DSKY_FAST=1 -DSKY_COST=1 -DCU_SKYB=6.2 -DCU_SOLVE=6.23 -DCU_SOLC=17980 -DIMU_FAST=1 -DCU_IMU=20500 -DSCATTER_DIAG=1 -DFEAT_TRI=1"
S3="-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2"
K="$LF $T0 $KERN"
mkdir -p ../build/gen ../bin
python3 make_ens.py ../build/gen/$name.cpp "$K -DPIPE_CAP=1.265e6 $S3 $C" "$K -DPIPE_CAP=1.275e6 $S3 -DMAX_FEATS=40 $C" "$K -DPIPE_CAP=1.265e6 $S3 -DSIG_PX=0.8 $C" \
    "$K -DPIPE_CAP=1.235e6 $S3 -DWIN=13 $C" "$K -DPIPE_CAP=1.265e6 $S3 -DDPF_Z0=2.6 $C"
g++ -O2 -std=c++17 -ffp-contract=off -D__wasm_simd128__ -D__wasm_bulk_memory__ -Ihostsimd -I. -I$S/runtime/native ../build/gen/$name.cpp host_run_enc.cpp -o ../bin/host_venc_$name
