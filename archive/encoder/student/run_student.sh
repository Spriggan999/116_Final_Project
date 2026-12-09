#!/bin/bash
# Student training turns under the GPU lock (same loop as enc/run_turn.sh, but through student/train_student.py).
#   bash student/run_student.sh student/configs/student-S1.yaml [max_minutes] [extra train.py args / key=value ...]
E=/var/tmp/realism-94445/enc
source $E/tools/env.sh
export PYTHONPATH=$E/pydeps:$E:$PYTHONPATH PYTHONUNBUFFERED=1
CFG=$1; MAXMIN=${2:-45}; shift; shift
NAME=$(basename "$CFG" .yaml)
LOG=$E/logs/train-$NAME${TAG:+-$TAG}.log
cd $E
while true; do
  flock $E/gpu.lock $PY student/train_student.py train --config "$CFG" --max-minutes "$MAXMIN" "$@" >> $LOG 2>&1
  rc=$?
  echo "$(date '+%F %T') turn ended rc=$rc" >> $LOG
  [ $rc -eq 3 ] || break
  sleep 30
done
