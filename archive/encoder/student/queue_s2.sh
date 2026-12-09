#!/usr/bin/env bash
# S2 green distillation (same recipe as S1-g-distill-v2). Teacher frozen once at launch. Resumable.
# relaunch: systemd-run --user --scope -q tmux -L persistent new -d -s enc-student-s2 'bash /var/tmp/realism-94445/enc/student/queue_s2.sh'
E=/var/tmp/realism-94445/enc; cd $E; source tools/env.sh
n=student-S2-g-distill-v2; mkdir -p ckpt/$n; T=ckpt/$n/teacher_frozen.pt
[ -f $T ] || { cp ckpt/teacher-s-v1/best.pt $T.tmp && mv $T.tmp $T; }
$PY -c "import torch;s=torch.load('$T',map_location='cpu',weights_only=True)['step'];print('teacher step',s);assert s>=1000" || exit 2
bash student/run_student.sh student/configs/student-S2-main-g-distill-v2.yaml 12 --hard-minutes 15
grep -q "\[done\] step 6000/6000" logs/train-student-S2-main-g-distill-v2.log && touch ckpt/$n/.done
