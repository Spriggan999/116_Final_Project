#!/bin/bash
set -u
cd /var/tmp/realism-94445/enc
for size in S0 S1 S2; do
  bash student/run_student.sh student/configs/student-smoke.yaml 15 "name=student-${size}-v0r" "model.student=$size" data.workers=3 train.val_batches=4 train.ckpt_minutes=1 --hard-minutes 16
done
