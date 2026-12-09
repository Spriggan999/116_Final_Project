#!/usr/bin/env bash
# ev.sh NAME... : hosteval of host_cheap_NAME vs host_cheap_c3base on selection+report sets -> fe_NAME.txt (cached, resumable)
H=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/hosttools/hosteval.py
B=/tmp/learned-94445/bin; cd /var/tmp/realism-94445/cheap3
for n in "$@"; do [ -s fe_$n.txt ] && continue
python3 $H $B/host_cheap_$n --ref $B/host_cheap_c3base --workers 6 --sets s3-dev s3-warehouse-dev s3-forest-dev s3-test s3-warehouse-test s3-forest-test s4-warehouse s4-forest test $(cat Lsets.txt) > fe_$n.tmp 2>&1 && \mv -f fe_$n.tmp fe_$n.txt
done
