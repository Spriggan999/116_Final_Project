#!/usr/bin/env bash
source /var/tmp/realism-94445/enc/tools/env.sh; B=/tmp/learned-94445/bin; T=/var/tmp/realism-94445/past/tools/rep.py
for b in mz20 mz20p dhi40 mvis10; do
  $PY -I $T run $B/host_past_$b --seeds 1 2 3 --workers 6 >> /var/tmp/realism-94445/past/job_rep2.log 2>&1
  { echo "== $b"; $PY -I $T cmp $B/host_past_ref $B/host_past_$b --seeds 1 2 3; } >> /var/tmp/realism-94445/past/rep2.txt 2>&1
done
