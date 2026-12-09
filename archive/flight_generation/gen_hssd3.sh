#!/usr/bin/env bash
export GEN_OUT_ROOT=/tmp/learned-94445/episodes GEN_SPOOL=/tmp/learned-94445/spool
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
G=/var/tmp/novel-approaches-94445/private/gen_agile2.py
MF=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/learned/tools/make_feeds.py
conv() { ls /tmp/learned-94445/episodes/$1/*.zip >/dev/null 2>&1 && $PY $MF /tmp/learned-94445/feeds/$1 /tmp/learned-94445/episodes/$1/*.zip >/dev/null && rm -f /tmp/learned-94445/episodes/$1/*.zip; }
one() { ls -d /tmp/learned-94445/feeds/$1/sim-$5-* >/dev/null 2>&1 && return; echo "=== $(date) $1 $5"; timeout -k 10 1200 $PY $G $1 $2 $3 $4 4 $5 || echo "=== SKIPPED $5"; conv $1; }
until grep -q "ALL DONE" /var/tmp/novel-approaches-94445/private/gen_bias3.log; do sleep 20; done
i=0; for s in 107734146_175999971 108294897_176710602 104348133_171513054 107734479_176000442; do i=$((i+1)); one hssd3 xxfast 3.0 $((17000 + i)) $s; done
echo "=== ALL DONE $(date)"
