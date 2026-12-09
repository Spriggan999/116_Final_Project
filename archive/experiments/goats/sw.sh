#!/usr/bin/env bash
# sw.sh NAME SRC "FLAGS" : host build + dev eval -> sweep.txt
G=/var/tmp/realism-94445/goats; cd $G; source ../enc/tools/env.sh
n=$1; src=$2; x=$3
./bh.sh $n $src $x > logs/bh_$n.txt 2>&1 || { echo "$n BUILD FAIL" >> sweep.txt; exit 1; }
L=$($PY -I ev.py /tmp/learned-94445/bin/host_gt_$n $n --workers ${W:-4} 2>&1 | tail -1 | cut -c1-330)
echo "$L | $src $x" >> sweep.txt; echo "$L"
