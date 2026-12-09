#!/bin/bash
# After teacher-s-v1 finishes: DONE marker, full evaluation (report_main.json), diag + side files (TAG final), W&B upload.
# Resumable: rerun the same command; finished stages are skipped.   bash recovery/teacher_v1_final.sh
E=/var/tmp/realism-94445/enc
export PYTHONPATH=${PYTHONPATH:-}
source $E/tools/env.sh
export PYTHONPATH=$E/pydeps:$E:$PYTHONPATH PYTHONUNBUFFERED=1
cd $E
D=$E/ckpt/teacher-s-v1; IX=$E/data/index/main-snapshot-b33b670b43b604d4.json; LOG=$E/logs/teacher-v1-final.log
until grep -q '^\[done\] step 30000/30000' $E/logs/train-teacher-s-main.log || [ -f $D/DONE ] || [ -f $D/EARLY_STOP ]; do sleep 60; done
[ -f $D/DONE ] || touch $D/DONE
python3 -c "import json,sys; sys.exit(0 if json.load(open('$D/report_main.json')).get('complete') else 1)" 2>/dev/null || \
  flock $E/gpu.lock $PY eval.py --ckpt $D/best.pt --splits val,heldout --max-batches 20 --probes --baselines \
     --real /var/tmp/realism-94445/real2/feeds/sets/real2-dev --out $D/report_main.json data.index=$IX >> $LOG 2>&1 || echo "eval FAILED" >> $LOG
bash $E/recovery/teacher_side_jobs.sh $D/best.pt final >> $LOG 2>&1
$PY recovery/log_teacher_eval_v1.py final >> $LOG 2>&1 || echo "wandb upload FAILED" >> $LOG
echo "$(date '+%F %T') final pipeline done" >> $LOG
