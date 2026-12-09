#!/usr/bin/env bash
# round-2 report-only flights: agile hard / xfast in unused houses 80-95 (4 per house), as feeds
export GEN_OUT_ROOT=/tmp/learned-94445/episodes2 GEN_SPOOL=/tmp/learned-94445/spool2
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
G=/var/tmp/novel-approaches-94445/private/gen_agile2.py
MF=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/learned/tools/make_feeds.py
one() { ls -d /tmp/learned-94445/feeds/$1/sim-$5-* >/dev/null 2>&1 && return; echo "=== $(date) $1 $5"
  timeout -k 10 1200 $PY $G $1 $2 $3 $4 4 $5 || echo "=== SKIPPED $5"
  ls /tmp/learned-94445/episodes2/$1/*.zip >/dev/null 2>&1 && $PY $MF /tmp/learned-94445/feeds/$1 /tmp/learned-94445/episodes2/$1/*.zip >/dev/null && rm -f /tmp/learned-94445/episodes2/$1/*.zip; }
for h in 80 81 82 83 84 85 86 87; do one test2-hard hard 2.5 $((11000 + h)) ProcTHOR-Train-$h; done
for h in 88 89 90 91 92 93 94 95; do one test2-xfast xfast 2.5 $((12000 + h)) ProcTHOR-Train-$h; done
echo "=== ALL DONE $(date)"
