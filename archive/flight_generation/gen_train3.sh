#!/usr/bin/env bash
# HSSD training houses, after gen_train2.sh has finished (one GPU job at a time)
until grep -q "ALL DONE" /var/tmp/novel-approaches-94445/private/gen_train2.log; do sleep 15; done
export GEN_OUT_ROOT=/tmp/learned-94445/episodes GEN_SPOOL=/tmp/learned-94445/spool
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
G=/var/tmp/novel-approaches-94445/private/gen_agile2.py
i=0
for s in 102816729 107734146_175999971 108294897_176710602 104348133_171513054 107734479_176000442 103997643_171030747 104862534_172226625 104348181_171513120; do
  i=$((i+1)); tier=$([ $((i % 2)) -eq 0 ] && echo xxfast || echo xfast)
  echo "=== $(date) t2-hssd $s $tier"
  timeout -k 10 1200 $PY $G t2-hssd $tier 2.5 $((9300 + i)) 4 $s || echo "=== SKIPPED $s"
  ls /tmp/learned-94445/episodes/t2-hssd/*.zip >/dev/null 2>&1 && $PY /home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/learned/tools/make_feeds.py /tmp/learned-94445/feeds/t2-hssd /tmp/learned-94445/episodes/t2-hssd/*.zip >/dev/null && rm -f /tmp/learned-94445/episodes/t2-hssd/*.zip
done
echo "=== ALL DONE $(date)"
