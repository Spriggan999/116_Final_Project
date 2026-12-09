#!/usr/bin/env bash
# fresh check flights, one house per simulate call (a crashing house is skipped); RAM disk
export GEN_OUT_ROOT=/tmp/learned-94445/episodes GEN_SPOOL=/tmp/learned-94445/spool
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
G=/var/tmp/novel-approaches-94445/private/gen_agile2.py
fill() {   # NAME TIER SEED WANT HOUSES...
  name=$1; tier=$2; seed=$3; want=$4; shift 4
  for h in "$@"; do
    have=$(ls /tmp/learned-94445/episodes/$name/*.zip 2>/dev/null | sed 's/.*Train-\([0-9]*\)-.*/\1/' | sort -u | wc -l)
    [ "$have" -ge "$want" ] && break
    ls /tmp/learned-94445/episodes/$name/sim-ProcTHOR-Train-$h-*.zip >/dev/null 2>&1 && continue
    echo "=== $(date) $name house $h (have $have)"
    timeout -k 10 1200 $PY $G $name $tier 2.5 $((seed + h)) 4 ProcTHOR-Train-$h || echo "=== SKIPPED house $h"
  done
}
fill fresh-hard hard 7000 4 120 122 123 128 129 132 133 134
fill fresh-xfast xfast 8000 4 125 126 127 130 131 135 136 137
echo "=== ALL DONE $(date)"
