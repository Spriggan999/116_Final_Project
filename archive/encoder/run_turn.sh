#!/bin/bash
# One or more training turns under the GPU lock. Owner: encteacher.
#   bash run_turn.sh configs/teacher-s.yaml [max_minutes] [extra train.py args...]
# Loops until train.py exits 0 (finished); between turns it releases the lock for 30 s so a waiting job gets the GPU.
E=/var/tmp/realism-94445/enc
source $E/tools/env.sh            # numpy 2.3.5 from enc/pydeps FIRST (myenv numpy 2.2.6 corrupts arrays), caches, W&B dirs, $PY
export PYTHONPATH=$E/pydeps:$E:$PYTHONPATH PYTHONUNBUFFERED=1
CFG=$1; MAXMIN=${2:-45}; shift; shift
NAME=$(basename "$CFG" .yaml)
cd $E
while true; do
  flock $E/gpu.lock $PY train.py --config "$CFG" --max-minutes "$MAXMIN" "$@" >> $E/logs/train-$NAME.log 2>&1
  rc=$?
  echo "$(date '+%F %T') turn ended rc=$rc" >> $E/logs/train-$NAME.log
  [ $rc -eq 3 ] || break
  sleep 30
done
