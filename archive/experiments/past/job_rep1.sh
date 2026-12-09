#!/usr/bin/env bash
source /var/tmp/realism-94445/enc/tools/env.sh; B=/tmp/learned-94445/bin; T=/var/tmp/realism-94445/past/tools/rep.py
$PY -I $T run $B/host_past_ref $B/host_past_hob4 $B/host_past_hob8 --seeds 1 2 3 --workers 6 > /var/tmp/realism-94445/past/job_rep1.log 2>&1
for b in hob4 hob8; do echo "== $b" ; $PY -I $T cmp $B/host_past_ref $B/host_past_$b --seeds 1 2 3; done > /var/tmp/realism-94445/past/rep1.txt 2>&1
