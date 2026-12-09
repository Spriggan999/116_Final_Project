#!/usr/bin/env bash
# bs.sh NAME [-D flags] -> /tmp/learned-94445/bin/host_st_NAME (stress runner, learned_lin_s3_lf base flags + extra)
N=$1; shift
L=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/learned
LF="-DSELECT_SIMD=1 -DSCORE_LANES=1 -DLK_LAZY=1 -DROW_FAST=1 -DMIRROR_SIMD=1 -DREKEY_CROP=1 -DINIT_DEFER=1 -DRANK_PRE=48"
cd $L && g++ -O2 -std=c++17 -ffp-contract=off -I../../../../runtime/native $(bash tools/flags.sh) -DSD_ADAPT=5 $LF "$@" lin/solution.cpp /var/tmp/rb-94445/host_stress.cpp -o /tmp/learned-94445/bin/host_st_$N &
cd $L && g++ -O2 -std=c++17 -ffp-contract=off -I../../../../runtime/native $(bash tools/flags.sh) -DSD_ADAPT=5 $LF "$@" lin/solution.cpp tools/host_run.cpp -o /tmp/learned-94445/bin/host_ll_$N &
wait
