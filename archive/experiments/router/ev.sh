#!/bin/bash
# ev.sh BIN REF SETGROUP(dev156|test) -> ev/<BIN>__<REF>__<group>.txt (host replay, paired)
cd /home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches
mkdir -p /var/tmp/realism-94445/router/ev
if [ "$3" = dev156 ]; then S="s3-dev s3-warehouse-dev s3-forest-dev agile-hard-dev agile-xfast-dev normal-dev $(ls /tmp/learned-94445/feeds | grep '^rd-' | tr '\n' ' ')"; fi
if [ "$3" = test ]; then S="s3-test s3-warehouse-test s3-forest-test s4-warehouse s4-forest agile-hard-test agile-xfast-test fresh-hard fresh-xfast heldout $(ls /tmp/learned-94445/feeds | grep '^test2-' | tr '\n' ' ') $(ls /tmp/learned-94445/feeds | grep '^rt-' | tr '\n' ' ') euroc-mh"; fi
python3 hosttools/hosteval.py /tmp/learned-94445/bin/host_vr_$1 --ref /tmp/learned-94445/bin/$2 --sets $S --workers ${W:-5} --per-flight > /var/tmp/realism-94445/router/ev/$1__$2__$3.tmp 2>&1 && \mv -f /var/tmp/realism-94445/router/ev/$1__$2__$3.tmp /var/tmp/realism-94445/router/ev/$1__$2__$3.txt
