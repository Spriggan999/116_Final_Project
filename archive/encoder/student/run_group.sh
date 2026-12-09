#!/bin/bash
# Several student runs AT ONCE inside ONE GPU-lock turn (students are tiny; the data loader is the bottleneck, so sharing a turn
# costs the other agents nothing extra). Each run is the unchanged shared trainer (through train_student.py), auto-resuming.
#   bash student/run_group.sh MAXMIN "NAME|CONFIG|key=value key=value ..." "NAME2|CONFIG2|..." ...
# A turn ends when every run has finished (rc 0) or yielded (rc 3: lock contended after MAXMIN minutes); loops until all are done.
E=/var/tmp/realism-94445/enc
source $E/tools/env.sh
export PYTHONPATH=$E/pydeps:$E:$PYTHONPATH PYTHONUNBUFFERED=1
MAXMIN=$1; shift
cd $E
turn=$(mktemp /var/tmp/realism-94445/enc/student/logs/turn.XXXXXX.sh)
{
  echo "cd $E"
  for spec in "$@"; do
    IFS='|' read -r name cfg ov <<< "$spec"
    echo "( [ -f ckpt/$name/.done ] || { $PY student/train_student.py train --config $cfg --max-minutes $MAXMIN name=$name $ov >> logs/train-$name.log 2>&1; rc=\$?; echo \"\$(date '+%F %T') turn ended rc=\$rc\" >> logs/train-$name.log; [ \$rc -eq 0 ] && touch ckpt/$name/.done; } ) &"
  done
  echo wait
} > $turn
while true; do
  flock $E/gpu.lock bash $turn
  left=0
  for spec in "$@"; do IFS='|' read -r name cfg ov <<< "$spec"; [ -f ckpt/$name/.done ] || { tail -1 logs/train-$name.log | grep -q "rc=3" && left=1; }; done
  [ $left -eq 1 ] || break
  sleep 30
done
rm -f $turn
