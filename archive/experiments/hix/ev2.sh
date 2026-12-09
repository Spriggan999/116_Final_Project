#!/usr/bin/env bash
# ev2.sh NAME : host eval of existing host_vhix_NAME on EXTRA dev sets (normal-dev2 + rd-*), paired vs ref -> res/X_NAME.txt
B=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
$PY $B/hosttools/hosteval.py /tmp/learned-94445/bin/host_vhix_$1 --ref /tmp/learned-94445/bin/host_vhik_vfy_e5k --workers ${W:-6} --sets normal-dev2 $(ls /tmp/learned-94445/feeds | grep '^rd-') > /var/tmp/realism-94445/hix/res/X_$1.txt 2>&1
tail -1 /var/tmp/realism-94445/hix/res/X_$1.txt
