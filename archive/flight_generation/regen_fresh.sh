#!/usr/bin/env bash
# regenerate the RAM-disk flight sets after a reboot (same houses and seeds as gen_train*.sh / gen_fresh2.sh), as feeds
export GEN_OUT_ROOT=/tmp/learned-94445/episodes GEN_SPOOL=/tmp/learned-94445/spool
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
G=/var/tmp/novel-approaches-94445/private/gen_agile2.py
MF=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/learned/tools/make_feeds.py
conv() { ls /tmp/learned-94445/episodes/$1/*.zip >/dev/null 2>&1 && $PY $MF /tmp/learned-94445/feeds/$1 /tmp/learned-94445/episodes/$1/*.zip >/dev/null && rm -f /tmp/learned-94445/episodes/$1/*.zip; }
one() { ls -d /tmp/learned-94445/feeds/$1/sim-$5-* >/dev/null 2>&1 && return; echo "=== $(date) $1 $5"; timeout -k 10 1200 $PY $G $1 $2 $3 $4 4 $5 || echo "=== SKIPPED $5"; conv $1; }
fill() { name=$1; tier=$2; seed=$3; want=$4; shift 4
  for h in "$@"; do
    have=$(ls -d /tmp/learned-94445/feeds/$name/sim-ProcTHOR-Train-* 2>/dev/null | sed 's/.*Train-\([0-9]*\)-.*/\1/' | sort -u | wc -l)
    [ "$have" -ge "$want" ] && break
    one $name $tier 2.5 $((seed + h)) ProcTHOR-Train-$h
  done; }
fill fresh-hard hard 7000 4 120 122 123 128 129 132 133 134
fill fresh-hard hard 7000 4 120 122 123 128 129 132 133 134
fill fresh-xfast xfast 8000 4 125 126 127 130 131 135 136 137
echo "=== ALL DONE $(date)"
