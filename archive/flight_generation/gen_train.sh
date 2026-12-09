#!/usr/bin/env bash
# training flights for the learned filter: RAM disk (the system disk is nearly full)
export GEN_OUT_ROOT=/tmp/learned-94445/episodes GEN_SPOOL=/tmp/learned-94445/spool
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
G=/var/tmp/novel-approaches-94445/private/gen_agile2.py
for spec in "train-hard hard 2.5 601 100 101 102 103" "train-xfast xfast 2.0 602 104 105 106 107" "train-med med 3.0 603 108 109 110 111"; do
  set -- $spec; name=$1; tier=$2; gb=$3; seed=$4; shift 4
  scenes=""; for h in "$@"; do scenes="$scenes ProcTHOR-Train-$h"; done
  echo "=== $(date) $name"
  $PY $G $name $tier $gb $seed 4 $scenes || echo "=== FAILED $name"
done
echo "=== ALL DONE $(date)"
