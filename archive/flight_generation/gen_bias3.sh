#!/usr/bin/env bash
export GEN_OUT_ROOT=/tmp/learned-94445/episodes GEN_SPOOL=/tmp/learned-94445/spool
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
G=/var/tmp/novel-approaches-94445/private/gen_agile2.py
MF=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/learned/tools/make_feeds.py
conv() { ls /tmp/learned-94445/episodes/$1/*.zip >/dev/null 2>&1 && $PY $MF /tmp/learned-94445/feeds/$1 /tmp/learned-94445/episodes/$1/*.zip >/dev/null && rm -f /tmp/learned-94445/episodes/$1/*.zip; }
one() { ls -d /tmp/learned-94445/feeds/$1/sim-$5-* >/dev/null 2>&1 && return; echo "=== $(date) $1 $5"; timeout -k 10 1200 $PY $G $1 $2 $3 $4 4 $5 || echo "=== SKIPPED $5"; conv $1; }
for h in 180 181 182 183; do one bias3-xfast xfast 3.0 $((15000 + h)) ProcTHOR-Train-$h; done
for h in 184 185 186 187; do one bias3-xxfast xxfast 3.0 $((16000 + h)) ProcTHOR-Train-$h; done
echo "=== ALL DONE $(date)"
