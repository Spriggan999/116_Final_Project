#!/usr/bin/env bash
B=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
$PY $B/hosttools/hosteval.py /tmp/learned-94445/bin/host_vhix_$1 --ref /tmp/learned-94445/bin/host_vhik_vfy_e5k --workers ${W:-6} --sets s3-test s3-warehouse-test s3-forest-test s4-warehouse s4-forest agile-hard-test agile-xfast-test fresh-hard fresh-xfast heldout test2-hard test2-xfast > /var/tmp/realism-94445/hix/res/TEST_$1.txt 2>&1
