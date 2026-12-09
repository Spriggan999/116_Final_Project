#!/usr/bin/env bash
# fresh check flights (houses never used): RAM disk
export GEN_OUT_ROOT=/tmp/learned-94445/episodes GEN_SPOOL=/tmp/learned-94445/spool
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
G=/var/tmp/novel-approaches-94445/private/gen_agile2.py
for spec in "fresh-hard hard 2.5 701 120 121 122 123" "fresh-xfast xfast 2.5 702 124 125 126 127"; do
  set -- $spec; name=$1; tier=$2; gb=$3; seed=$4; shift 4
  scenes=""; for h in "$@"; do scenes="$scenes ProcTHOR-Train-$h"; done
  echo "=== $(date) $name"
  $PY $G $name $tier $gb $seed 4 $scenes || echo "=== FAILED $name"
done
echo "=== ALL DONE $(date)"
