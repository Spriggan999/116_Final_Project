#!/usr/bin/env bash
# more normal-difficulty dev flights (default viobench simulate settings, start hover), one house per call, as feeds
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
MF=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/learned/tools/make_feeds.py
OUT=/tmp/learned-94445/episodes3/normal-dev2; mkdir -p $OUT /tmp/learned-94445/spool3
export VIOBENCH_SPOOL=/tmp/learned-94445/spool3
for h in 112 113 114 115 116 117 118 119 164 165 166 167 168 169 170 171 172 173 174 175 176 177 178 179; do
  ls -d /tmp/learned-94445/feeds/normal-dev2/sim-ProcTHOR-Train-$h-* >/dev/null 2>&1 && continue
  echo "=== $(date) $h"
  timeout -k 10 1200 $PY /var/tmp/novel-approaches-94445/private/gen_normal2.py $OUT $((13000 + h)) 2 ProcTHOR-Train-$h || echo "=== SKIPPED $h"
  ls $OUT/*.zip >/dev/null 2>&1 && $PY $MF /tmp/learned-94445/feeds/normal-dev2 $OUT/*.zip >/dev/null && rm -f $OUT/*.zip
done
echo "=== ALL DONE $(date)"
