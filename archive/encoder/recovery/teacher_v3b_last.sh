#!/bin/bash
# v3b alternative: side files from the LAST checkpoint (step 4000, EMA) -> ckpt/teacher-s-v3b/side_last (READY marker). Resumable.
E=/var/tmp/realism-94445/enc
export PYTHONPATH=${PYTHONPATH:-}
source $E/tools/env.sh
export PYTHONPATH=$E/pydeps:$E:$PYTHONPATH PYTHONUNBUFFERED=1
cd $E
D=$E/ckpt/teacher-s-v3b; S=$D/side_last; LOG=$E/logs/teacher-v3b.log
[ -f $S/READY ] && exit 0
[ -f $D/ckpt_last4000.pt ] || cp $D/last.pt $D/ckpt_last4000.pt
flock $E/gpu.lock $PY export.py --ckpt $D/ckpt_last4000.pt --side-out $S \
   --sets yaw-dev r3-v7f-dev r3-v8f-dev real2-dev s3-dev s3-forest-dev s3-warehouse-dev s3-warehouse-dev2 s3-forest-dev2 --bs 32 >> $LOG 2>&1 || { echo "$(date '+%F %T') side_last export FAILED" >> $LOG; exit 1; }
[ -e $S/r3-v7b-dev ] || ln -s r3-v7f-dev $S/r3-v7b-dev
$PY downstream/tools/side_stats.py $S > $S/side_stats_downstream.txt 2>&1
$PY checks/side_drift.py $S > $S/side_drift.txt 2>&1
touch $S/READY; echo "$(date '+%F %T') side_last READY: $S" >> $LOG
