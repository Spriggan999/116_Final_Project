#!/usr/bin/env bash
# colour ablation v2 (S1 level, equal measured fuel): sequential, each in GPU-lock turns (12 min, hard 15), resumable.
# relaunch: systemd-run --user --scope tmux -L persistent new -d -s enc-student-train 'bash /var/tmp/realism-94445/enc/student/queue_v2.sh'
E=/var/tmp/realism-94445/enc; cd $E
for ch in ${CHANS:-g rgb mix2 mix1}; do
  n=student-S1-$ch-v2
  [ -f ckpt/$n/.done ] && continue
  bash student/run_student.sh student/configs/student-S1-main-$ch-v2.yaml 12 --hard-minutes 15
  grep -q "\[done\] step 6000/6000" logs/train-student-S1-main-$ch-v2.log && touch ckpt/$n/.done
  [ -f ckpt/$n/.done ] || { echo "$n not done; stop" >> student/logs/queue_v2.log; exit 1; }
done
