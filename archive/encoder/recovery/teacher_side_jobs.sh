#!/bin/bash
# encteacher short GPU jobs (each under gpu.lock, skipped when its marker exists). Usage: bash recovery/teacher_side_jobs.sh CKPT TAG [CKPT_DIR_NAME, default teacher-s-v1]
# TAG names outputs: ckpt/teacher-s-v1/{diag_TAG.json, side_TAG/}. Resumable: rerun the same command.
E=/var/tmp/realism-94445/enc
export PYTHONPATH=${PYTHONPATH:-}
source $E/tools/env.sh
export PYTHONPATH=$E/pydeps:$E:$PYTHONPATH PYTHONUNBUFFERED=1
cd $E
CK=$1; TAG=$2; D=$E/ckpt/${3:-teacher-s-v1}; IX=$E/data/index/main-snapshot-b33b670b43b604d4.json
LOG=$E/logs/teacher-side-$TAG.log
SNAP=$D/ckpt_$TAG.pt
[ -f $SNAP ] || cp $CK $SNAP          # freeze the checkpoint used (best.pt keeps changing)
if [ ! -f $D/diag_$TAG.json ]; then
  flock $E/gpu.lock $PY checks/pose_depth_diag.py --ckpt $SNAP --index $IX --splits val,heldout --batches 12 --out $D/diag_$TAG.json >> $LOG 2>&1 || echo "diag FAILED" >> $LOG
fi
if [ ! -f $D/side_$TAG/export_meta.json ]; then
  flock $E/gpu.lock $PY export.py --ckpt $SNAP --side-out $D/side_$TAG --sets yaw-dev r3-v7f-dev r3-v8f-dev real2-dev s3-dev s3-forest-dev s3-warehouse-dev --bs 32 >> $LOG 2>&1 || echo "export FAILED" >> $LOG
fi
[ -e $D/side_$TAG/r3-v7b-dev ] || ln -s r3-v7f-dev $D/side_$TAG/r3-v7b-dev   # same frames (hardlinked), so the r3-v7b-dev depth oracle applies
ST=$E/downstream/tools/side_stats.py; [ -f $ST ] || ST=$E/student/tools/side_stats.py
$PY $ST $D/side_$TAG > $D/side_$TAG/side_stats.txt 2>&1
echo "$(date '+%F %T') jobs done" >> $LOG
