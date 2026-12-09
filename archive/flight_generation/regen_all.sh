#!/usr/bin/env bash
# regenerate the RAM-disk flight sets after a reboot (same houses and seeds as gen_train*.sh / gen_fresh2.sh), as feeds
export GEN_OUT_ROOT=/tmp/learned-94445/episodes GEN_SPOOL=/tmp/learned-94445/spool
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
G=/var/tmp/novel-approaches-94445/private/gen_agile2.py
MF=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/learned/tools/make_feeds.py
conv() { ls /tmp/learned-94445/episodes/$1/*.zip >/dev/null 2>&1 && $PY $MF /tmp/learned-94445/feeds/$1 /tmp/learned-94445/episodes/$1/*.zip >/dev/null && rm -f /tmp/learned-94445/episodes/$1/*.zip; }
one() { ls -d /tmp/learned-94445/feeds/$1/sim-$5-* >/dev/null 2>&1 && return; echo "=== $(date) $1 $5"; timeout -k 10 1200 $PY $G $1 $2 $3 $4 4 $5 || echo "=== SKIPPED $5"; conv $1; }
for h in 100 101 102 103; do one train-hard hard 2.5 601 ProcTHOR-Train-$h; done
for h in 104 105 106 107; do one train-xfast xfast 2.0 602 ProcTHOR-Train-$h; done
for h in 108 109 110 111; do one train-med med 3.0 603 ProcTHOR-Train-$h; done
for h in 140 141 142 143 144 145 146 147; do one t2-hard hard 2.0 $((9000 + h)) ProcTHOR-Train-$h; done
for h in 148 149 150 151 152 153 154 155; do one t2-xfast xfast 3.0 $((9100 + h)) ProcTHOR-Train-$h; done
for h in 156 157 158 159 160 161 162 163; do one t2-xxfast xxfast 2.5 $((9200 + h)) ProcTHOR-Train-$h; done
i=0
for s in 102816729 107734146_175999971 108294897_176710602 104348133_171513054 107734479_176000442 103997643_171030747 104862534_172226625 104348181_171513120; do
  i=$((i+1)); tier=$([ $((i % 2)) -eq 0 ] && echo xxfast || echo xfast); one t2-hssd $tier 2.5 $((9300 + i)) $s
done
fill() { name=$1; tier=$2; seed=$3; want=$4; shift 4
  for h in "$@"; do
    have=$(ls -d /tmp/learned-94445/feeds/$name/sim-ProcTHOR-Train-* 2>/dev/null | sed 's/.*Train-\([0-9]*\)-.*/\1/' | sort -u | wc -l)
    [ "$have" -ge "$want" ] && break
    one $name $tier 2.5 $((seed + h)) ProcTHOR-Train-$h
  done; }
fill fresh-hard hard 7000 4 120 122 123 128 129 132 133 134
fill fresh-xfast xfast 8000 4 125 126 127 130 131 135 136 137
echo "=== ALL DONE $(date)"
