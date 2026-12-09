#!/bin/bash
# ev.sh dev|test BIN [REF]: hosteval on the set group, full output in res/<bin>_<grp>.txt, grouped summary to stdout
M=/var/tmp/realism-94445/mid; source $M/sets.sh; H=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/hosttools
g=$1; b=$2; ref=${3:-/tmp/learned-94445/bin/host_vmini_mw_md6}
[ $g = dev ] && S=$DEV || S=$TEST
o=$M/res/$(basename $b)_vs_$(basename $ref)_$g.txt
python3 $H/hosteval.py $b --ref $ref --sets $S --workers ${WK:-6} --per-flight > $o 2>&1
python3 $M/grp.py $o
