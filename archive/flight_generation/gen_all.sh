#!/usr/bin/env bash
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
G=/var/tmp/novel-approaches-94445/private/gen_agile.py
cd /var/tmp/novel-approaches-94445/private
for spec in "agile-hard-dev hard 2.5 401 64 65 66 67" "agile-xfast-dev xfast 2.5 402 64 65 66 67" \
            "agile-hard-test hard 2.5 501 196 197 198 199" "agile-xfast-test xfast 2.5 502 196 197 198 199"; do
  set -- $spec; name=$1; tier=$2; gb=$3; seed=$4; shift 4
  scenes=""; for h in "$@"; do scenes="$scenes ProcTHOR-Train-$h"; done
  echo "=== $(date) $name"
  $PY $G $name $tier $gb $seed 4 $scenes || echo "=== FAILED $name"
done
echo "=== ALL DONE $(date)"
