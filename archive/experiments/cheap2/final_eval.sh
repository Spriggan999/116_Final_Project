#!/usr/bin/env bash
# final_eval.sh BIN REF OUT : hosteval of host twin BIN vs REF on selection + report sets -> OUT (resumable via hosteval cache)
H=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/hosttools/hosteval.py
B=/tmp/learned-94445/bin; cd /var/tmp/realism-94445/cheap2
python3 $H $B/host_cheap_$1 --ref $B/host_cheap_$2 --workers 5 --sets s3-dev s3-warehouse-dev s3-forest-dev s3-test s3-warehouse-test s3-forest-test s4-warehouse s4-forest test $(cat Lsets.txt) > $3.tmp 2>&1 && \mv -f $3.tmp $3
