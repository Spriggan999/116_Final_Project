#!/bin/bash
# teacher-s-v3 end to end (resumable; rerun the same command after a gap):
#  -> fill boost_sources -> train (GPU lock, 15-min turns) with a 10:10 stop guard -> side_final (7 dev sets) + side_stats + side_drift
#  -> diag + eval on the pinned snapshot + W&B upload.
E=/var/tmp/realism-94445/enc
export PYTHONPATH=${PYTHONPATH:-}
source $E/tools/env.sh
export PYTHONPATH=$E/pydeps:$E:$PYTHONPATH PYTHONUNBUFFERED=1
cd $E
D=$E/ckpt/teacher-s-v3; LOG=$E/logs/teacher-v3-watch.log; TL=$E/logs/train-teacher-s-v3.log; CFG=configs/teacher-s-v3.yaml
log() { echo "$(date '+%F %T') $*" >> $LOG; }
after() { [ $(date +%s) -ge $(date -d "$1" +%s) ]; }
mkdir -p $D
if [ ! -f $D/LAUNCHED ]; then
  log "waiting for snapshot with a new train source"
  until SRC=$($PY recovery/teacher_v3_watch.py check 2>>$LOG); do
    if after 10:00; then log "no new snapshot by 10:00: v3 NOT started"; exit 0; fi
    sleep 120
  done
  log "new train source(s): $SRC"
  $PY recovery/teacher_v3_watch.py pin >> $LOG 2>&1; rc=$?
  if [ $rc -ne 0 ]; then log "pin/audit/leak check FAILED rc=$rc (see recovery/main-teacher-v3-audit.json): v3 NOT started"; exit 0; fi
  sed -i "s#boost_sources: \[[^]]*\]#boost_sources: [$SRC]#" $CFG
  grep -q "boost_sources: \[$SRC\]" $CFG || { log "could not set boost_sources"; exit 0; }
  touch $D/LAUNCHED
fi
if [ ! -f $D/DONE ]; then
  ( until [ -f $D/DONE ] || after 10:10; do sleep 30; done
    if [ ! -f $D/DONE ]; then log "10:10 guard: STOP"; touch $D/EARLY_STOP $D/STOP; fi ) &
  GUARD=$!
  log "training"
  bash run_turn.sh $CFG 15 --hard-minutes 16
  touch $D/DONE; kill $GUARD 2>/dev/null
  log "training ended: $(grep -E '^\[done\]|STOP file found' $TL | tail -1)"
fi
if [ ! -f $D/side_final/export_meta.json ]; then
  [ -f $D/ckpt_final.pt ] || cp $D/best.pt $D/ckpt_final.pt
  log "side export"
  flock $E/gpu.lock $PY export.py --ckpt $D/ckpt_final.pt --side-out $D/side_final \
     --sets yaw-dev r3-v7f-dev r3-v8f-dev real2-dev s3-dev s3-forest-dev s3-warehouse-dev s3-warehouse-dev2 s3-forest-dev2 --bs 32 >> $LOG 2>&1 || log "export FAILED"
fi
if [ -f $D/side_final/export_meta.json ] && [ ! -f $D/side_final/side_drift.txt ]; then
  $PY downstream/tools/side_stats.py $D/side_final > $D/side_final/side_stats_downstream.txt 2>&1
  $PY checks/side_drift.py $D/side_final > $D/side_final/side_drift.txt 2>&1
  touch $D/side_final/READY
  log "side files READY: $D/side_final"
fi
IX=$E/recovery/main-teacher-v3.json
[ -f $D/diag_final.json ] || flock $E/gpu.lock $PY checks/pose_depth_diag.py --ckpt $D/ckpt_final.pt --index $IX --splits val,heldout --batches 12 --out $D/diag_final.json >> $LOG 2>&1
python3 -c "import json,sys; sys.exit(0 if json.load(open('$D/report_main.json')).get('complete') else 1)" 2>/dev/null || \
  flock $E/gpu.lock $PY eval.py --ckpt $D/ckpt_final.pt --splits val,heldout --max-batches 20 --probes --baselines \
     --real /var/tmp/realism-94445/real2/feeds/sets/real2-dev --out $D/report_main.json data.index=$IX >> $LOG 2>&1 || log "eval FAILED"
sed -e "s#teacher-s-v2#teacher-s-v3#g; s#'train_run': 'nt0owpgb'#'train_run': 'teacher-s-v3'#" recovery/log_teacher_eval_v2.py > recovery/log_teacher_eval_v3.py
$PY recovery/log_teacher_eval_v3.py final >> $LOG 2>&1 || log "wandb upload FAILED"
log "v3 pipeline done"
