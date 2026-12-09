#!/bin/bash
# teacher-s-v3b: train (lock, 15-min turns, 10:00 STOP guard) -> side_final (9 sets) + side_stats + side_drift + READY -> diag, eval, W&B. Resumable.
E=/var/tmp/realism-94445/enc
export PYTHONPATH=${PYTHONPATH:-}
source $E/tools/env.sh
export PYTHONPATH=$E/pydeps:$E:$PYTHONPATH PYTHONUNBUFFERED=1
cd $E
D=$E/ckpt/teacher-s-v3b; S=$D/side_final; LOG=$E/logs/teacher-v3b.log; TL=$E/logs/train-teacher-s-v3b.log; IX=$E/recovery/main-teacher-v3b.json
log() { echo "$(date '+%F %T') $*" >> $LOG; }
after() { [ $(date +%s) -ge $(date -d "$1" +%s) ]; }
mkdir -p $D
if [ ! -f $D/DONE ]; then
  ( until [ -f $D/DONE ] || after 10:00; do sleep 30; done
    [ -f $D/DONE ] || { log "10:00 guard: STOP"; touch $D/EARLY_STOP $D/STOP; } ) &
  GUARD=$!
  log "training"
  bash run_turn.sh configs/teacher-s-v3b.yaml 15 --hard-minutes 16
  touch $D/DONE; kill $GUARD 2>/dev/null
  log "training ended: $(grep -E '^\[done\]|STOP file found' $TL | tail -1)"
fi
if [ ! -f $S/READY ]; then
  [ -f $D/ckpt_final.pt ] || cp $D/best.pt $D/ckpt_final.pt
  flock $E/gpu.lock $PY export.py --ckpt $D/ckpt_final.pt --side-out $S \
     --sets yaw-dev r3-v7f-dev r3-v8f-dev real2-dev s3-dev s3-forest-dev s3-warehouse-dev s3-warehouse-dev2 s3-forest-dev2 --bs 32 >> $LOG 2>&1 || { log "export FAILED"; exit 1; }
  [ -e $S/r3-v7b-dev ] || ln -s r3-v7f-dev $S/r3-v7b-dev
  $PY downstream/tools/side_stats.py $S > $S/side_stats_downstream.txt 2>&1
  $PY checks/side_drift.py $S > $S/side_drift.txt 2>&1
  touch $S/READY; log "side files READY: $S"
fi
[ -f $D/diag_final.json ] || flock $E/gpu.lock $PY checks/pose_depth_diag.py --ckpt $D/ckpt_final.pt --index $IX --splits val,heldout --batches 12 --out $D/diag_final.json >> $LOG 2>&1
python3 -c "import json,sys; sys.exit(0 if json.load(open('$D/report_main.json')).get('complete') else 1)" 2>/dev/null || \
  flock $E/gpu.lock $PY eval.py --ckpt $D/ckpt_final.pt --splits val,heldout --max-batches 20 --probes --baselines \
     --real /var/tmp/realism-94445/real2/feeds/sets/real2-dev --out $D/report_main.json data.index=$IX >> $LOG 2>&1 || log "eval FAILED"
sed -e "s#teacher-s-v2#teacher-s-v3b#g; s#'train_run': 'nt0owpgb'#'train_run': 'teacher-s-v3b'#" recovery/log_teacher_eval_v2.py > recovery/log_teacher_eval_v3b.py
$PY recovery/log_teacher_eval_v3b.py final >> $LOG 2>&1 || log "wandb upload FAILED"
log "v3b pipeline done"
