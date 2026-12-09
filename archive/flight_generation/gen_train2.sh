#!/usr/bin/env bash
# more and faster training flights: one house per call, converted to feeds, zips deleted (RAM disk)
export GEN_OUT_ROOT=/tmp/learned-94445/episodes GEN_SPOOL=/tmp/learned-94445/spool
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
G=/var/tmp/novel-approaches-94445/private/gen_agile2.py
one() {   # NAME TIER GB SEED SCENE
  echo "=== $(date) $1 $5"
  timeout -k 10 1200 $PY $G $1 $2 $3 $4 4 $5 || echo "=== SKIPPED $5"
  ls /tmp/learned-94445/episodes/$1/*.zip >/dev/null 2>&1 && $PY /home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/learned/tools/make_feeds.py /tmp/learned-94445/feeds/$1 /tmp/learned-94445/episodes/$1/*.zip >/dev/null && rm -f /tmp/learned-94445/episodes/$1/*.zip
}
for h in 140 141 142 143 144 145 146 147; do one t2-hard hard 2.0 $((9000 + h)) ProcTHOR-Train-$h; done
for h in 148 149 150 151 152 153 154 155; do one t2-xfast xfast 3.0 $((9100 + h)) ProcTHOR-Train-$h; done
for h in 156 157 158 159 160 161 162 163; do one t2-xxfast xxfast 2.5 $((9200 + h)) ProcTHOR-Train-$h; done
i=0; for s in ; do i=$((i+1)); one t2-hssd $([ $((i % 2)) -eq 0 ] && echo xxfast || echo xfast) 2.5 $((9300 + i)) $s; done
echo "=== ALL DONE $(date)"
