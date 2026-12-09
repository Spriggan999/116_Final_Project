#!/usr/bin/env bash
# evm.sh NAME MOUNT... : hosteval host_cheap_NAME on the remounted sets (suffix -MOUNT) vs ref (REF, default fz3) -> m_NAME_MOUNT.txt
H=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/hosttools/hosteval.py
B=/tmp/learned-94445/bin; cd /var/tmp/realism-94445/cheap5; n=$1; shift; REF=${REF:-fz3}
SETS=${SETS:-"s3-dev s3-warehouse-dev s3-forest-dev agile-hard-dev agile-xfast-dev normal-dev"}
for m in "$@"; do [ -s m_${n}_$m.txt ] && continue
python3 $H $B/host_cheap_$n --ref $B/host_cheap_$REF --workers 6 --sets $(for s in $SETS; do echo $s-$m; done) > m_${n}_$m.tmp 2>&1 && \mv -f m_${n}_$m.tmp m_${n}_$m.txt
done
