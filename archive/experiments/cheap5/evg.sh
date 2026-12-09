#!/usr/bin/env bash
# evg.sh NAME... : host_cheap_NAME vs host_cheap_c5a5 on dev sets + L-level dev sets (rd-*) -> g_NAME.txt
H=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/hosttools/hosteval.py
B=/tmp/learned-94445/bin; cd /var/tmp/realism-94445/cheap5
for n in "$@"; do [ -s g_$n.txt ] && continue
python3 $H $B/host_cheap_$n --ref $B/host_cheap_${REF:-c5a5} --workers 6 --sets s3-dev s3-warehouse-dev s3-forest-dev agile-hard-dev agile-xfast-dev normal-dev $(grep -o "rd-[^ ]*" Lsets.txt) > g_$n.tmp 2>&1 && \mv -f g_$n.tmp g_$n.txt
done
