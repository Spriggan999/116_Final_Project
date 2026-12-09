#!/bin/bash
E=/var/tmp/realism-94445/enc
export PYTHONPATH=${PYTHONPATH:-}
source $E/tools/env.sh
export PYTHONPATH=$E/pydeps:$E:$PYTHONPATH PYTHONUNBUFFERED=1
cd $E
flock $E/gpu.lock $PY train.py --config configs/teacher-s-v3.yaml --no-wandb --max-minutes 4 --hard-minutes 5 name=teacher-s-v3-smoke \
  data.index=$E/recovery/main-teacher-v2.json 'data.boost_sources=[ours_wh8]' train.total_steps=60 train.val_every=50 train.val_batches=2 train.heldout_batches=1 \
  > $E/logs/train-teacher-s-v3-smoke.log 2>&1
echo "rc=$?" >> $E/logs/train-teacher-s-v3-smoke.log
