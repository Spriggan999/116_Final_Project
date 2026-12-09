#!/usr/bin/env bash
# after the pause: mix2 colour run and S2 distillation (both GPU-lock turns), evaluations of finished runs. Idempotent.
E=/var/tmp/realism-94445/enc; cd $E
bash student/gpu_pause_wait.sh
until [ -f ckpt/student-S1-g-distill-v2/.done ]; do sleep 30; done
grep -q PAUSED ckpt/student-S1-mix2-v2/SKIPPED.txt 2>/dev/null && rm -f ckpt/student-S1-mix2-v2/.done ckpt/student-S1-mix2-v2/SKIPPED.txt
bash student/eval_ckpt.sh ckpt/student-S1-g-distill-v2/last.pt
[ -f ckpt/student-S2-g-distill-v2/.done ] || bash student/queue_s2.sh &
[ -f ckpt/student-S1-mix2-v2/.done ] || CHANS=mix2 bash student/queue_v2.sh &
wait
bash student/eval_ckpt.sh ckpt/student-S2-g-distill-v2/last.pt
bash student/eval_ckpt.sh ckpt/student-S1-mix2-v2/last.pt
