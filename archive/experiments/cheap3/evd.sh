#!/usr/bin/env bash
# evd.sh NAME... : hosteval on SELECTION sets only (s3 dev + agile/normal dev) -> fd_NAME.txt
H=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/hosttools/hosteval.py
B=/tmp/learned-94445/bin; cd /var/tmp/realism-94445/cheap3
for n in "$@"; do [ -s fd_$n.txt ] && continue
python3 $H $B/host_cheap_$n --ref $B/host_cheap_c3base --workers 6 --sets s3-dev s3-warehouse-dev s3-forest-dev agile-hard-dev agile-xfast-dev normal-dev > fd_$n.tmp 2>&1 && \mv -f fd_$n.tmp fd_$n.txt
done
