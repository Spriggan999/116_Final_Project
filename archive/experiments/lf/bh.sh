#!/usr/bin/env bash
# bh.sh NAME [-D flags...] -> /tmp/learned-94445/bin/host_ll_NAME
N=$1; shift
L=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/learned
cd $L && g++ -O2 -std=c++17 -ffp-contract=off -I../../../../runtime/native $(bash tools/flags.sh) -DSD_ADAPT=5 "$@" lin/solution.cpp tools/host_run.cpp -o /tmp/learned-94445/bin/host_ll_$N
