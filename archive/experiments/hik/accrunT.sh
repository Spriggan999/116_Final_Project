#!/bin/bash
V=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches
H=/var/tmp/realism-94445/hik; B=/tmp/learned-94445/bin
for b in e5k e5c e5lf; do
  python3 $V/hosttools/hosteval.py $B/host_vhik_$b --ref $B/host_vhi_e5L --sets test --workers ${W:-6} > $H/accT_$b.txt.tmp 2>&1 && mv -f $H/accT_$b.txt.tmp $H/accT_$b.txt
done
