#!/usr/bin/env bash
# cand.sh NAME "FLAGS" [NULLS="0 1 2"] [PHASES="0 3 7 13"]: build DET_RR0 variants, replay sims, average -> res/NAME_avg
set -e; cd /var/tmp/realism-94445/takeoff; source /var/tmp/realism-94445/enc/tools/env.sh
N=$1; FL=$2; NULLS=${3:-"0 1 2"}; PHS=${4:-"0 3 7 13"}
SETS="s3-dev s3-warehouse-dev s3-forest-dev s3-warehouse-dev2 s3-forest-dev2 yaw-dev train-hard train-med r3-v7f-dev r3-v8f-dev"
dirs=""
for r in $NULLS; do
  b=${N}_n$r; [ -x /tmp/learned-94445/bin/host_rf_to_$b ] || ./bld.sh host $b "$FL -DDET_RR0=$r"
  $PY -I tools/rep.py host_rf_to_$b --phases $PHS --sets $SETS --workers ${W:-6} > /dev/null
  for p in $PHS; do dirs="$dirs to_${b}_p$p"; done
done
$PY -I tools/avgm.py ${N}_avg $dirs
echo "$(date +%H:%M) $N done: $dirs" >> logs/cand_done.txt
