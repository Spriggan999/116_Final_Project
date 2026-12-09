#!/bin/bash
# teacher-s-v2 downstream deliveries (resumable; rerun the same command):
#  1) interim: as soon as v2 has validated step >= 10000, freeze best.pt -> diag + side files (TAG interim)
#  2) final: when v2 finishes ("[done] step 20000/20000") or ckpt/teacher-s-v2/EARLY_STOP exists: DONE, eval on main-v2 (report_main.json),
#     diag + side files (TAG final).
E=/var/tmp/realism-94445/enc
export PYTHONPATH=${PYTHONPATH:-}
source $E/tools/env.sh
export PYTHONPATH=$E/pydeps:$E:$PYTHONPATH PYTHONUNBUFFERED=1
cd $E
D=$E/ckpt/teacher-s-v2; IX=$E/data/index/main-snapshot-b33b670b43b604d4.json; LOG=$E/logs/teacher-v2-pipeline.log; TL=$E/logs/train-teacher-s-v2.log
finished() { grep -q '^\[done\] step 20000/20000' $TL 2>/dev/null || [ -f $D/EARLY_STOP ]; }
if [ ! -f $D/side_interim/export_meta.json ]; then
  until grep -qE '^\[val\] step (1[0-9]{4}|20000) ' $TL 2>/dev/null || finished; do sleep 60; done
  finished || bash $E/recovery/teacher_side_jobs.sh $D/best.pt interim teacher-s-v2 >> $LOG 2>&1
fi
until finished; do sleep 60; done
[ -f $D/DONE ] || touch $D/DONE
python3 -c "import json,sys; sys.exit(0 if json.load(open('$D/report_main.json')).get('complete') else 1)" 2>/dev/null || \
  flock $E/gpu.lock $PY eval.py --ckpt $D/best.pt --splits val,heldout --max-batches 20 --probes --baselines \
     --real /var/tmp/realism-94445/real2/feeds/sets/real2-dev --out $D/report_main.json data.index=$IX >> $LOG 2>&1 || echo "eval FAILED" >> $LOG
bash $E/recovery/teacher_side_jobs.sh $D/best.pt final teacher-s-v2 >> $LOG 2>&1
echo "$(date '+%F %T') v2 pipeline done" >> $LOG
