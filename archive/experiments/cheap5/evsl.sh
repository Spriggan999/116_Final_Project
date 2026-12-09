#!/usr/bin/env bash
H=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/hosttools/hosteval.py
B=/tmp/learned-94445/bin; S=$(ls /tmp/learned-94445/feeds | grep -E "^(sl|tl)-")
python3 $H $B/host_cheap_fz3 $B/host_cheap_c5a5 $B/host_cheap_c5g8s5 --ref $B/host_cheap_still --workers 6 --sets $S 2>&1 | grep -E "==|n="
