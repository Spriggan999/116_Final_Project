#!/usr/bin/env bash
# bh.sh NAME [SRC.cpp] -- [-D...] : host replay binary /tmp/learned-94445/bin/host_gt_NAME
set -e; n=$1; src=$2; shift 2
g++ -O2 -std=c++17 -I/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/runtime/native "$@" /var/tmp/realism-94445/goats/src/$src /var/tmp/realism-94445/goats/src/host_run_p.cpp -o /tmp/learned-94445/bin/host_gt_$n
