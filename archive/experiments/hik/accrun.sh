#!/bin/bash
# accrun.sh : paired host accuracy vs host_vhi_e5L (resumable: hosteval caches per flight)
V=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches
H=/var/tmp/realism-94445/hik; B=/tmp/learned-94445/bin
SETS="s3-dev s3-test s3-warehouse-dev s3-warehouse-test s3-forest-dev s3-forest-test s4-warehouse s4-forest"
for b in e5k e5c e5lf; do
  python3 $V/hosttools/hosteval.py $B/host_vhik_$b --ref $B/host_vhi_e5L --sets $SETS --workers 6 > $H/acc_$b.txt.tmp 2>&1 && mv -f $H/acc_$b.txt.tmp $H/acc_$b.txt
done
