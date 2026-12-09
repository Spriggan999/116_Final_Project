#!/usr/bin/env bash
# bh.sh NAME [-D flags...] -> /var/tmp/acc-94445/bin/host_NAME (rb flags + extra)
N=$1; shift
L=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/learned
cd $L && g++ -O2 -std=c++17 -ffp-contract=off -I../../../../runtime/native $(bash tools/flags.sh) -DSD_ADAPT=5 $(cat /var/tmp/acc-94445/rbflags.txt) "$@" lin/solution.cpp tools/host_run.cpp -o /var/tmp/acc-94445/bin/host_$N
