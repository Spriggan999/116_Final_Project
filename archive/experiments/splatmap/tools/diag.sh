#!/usr/bin/env bash
# diag.sh BIN OUTNAME : SM_DIAG stats for every flight of the dev sets (skip 0) -> diag/OUTNAME.txt
B=/tmp/learned-94445/bin/host_rf_$1; O=/var/tmp/realism-94445/splatmap/diag/$2.txt; : > $O
for s in s3-dev s3-warehouse-dev s3-forest-dev s3-warehouse-dev2 s3-forest-dev2 yaw-dev r3-v7f-dev r3-v8f-dev real2-dev; do
  for f in /tmp/learned-94445/feeds/$s/*/; do echo "$s $(basename $f)"; done
done | xargs -P 6 -L 1 bash -c 'f=/tmp/learned-94445/feeds/$0/$1; r=$(SM_GT=$f '$B' $f /dev/null 2>&1 | grep -E "SMD|rmse" | tr "\n" " "); echo "$0 $1 $r"' >> $O
