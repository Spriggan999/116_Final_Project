#!/usr/bin/env bash
# distillation run for the chosen colour variant CH: freezes the newest teacher-s-v1/best.pt (step >= 1000) once, then GPU-lock turns.
# relaunch: systemd-run --user --scope tmux -L persistent new -d -s enc-student-distill 'CH=g bash /var/tmp/realism-94445/enc/student/queue_distill.sh'
E=/var/tmp/realism-94445/enc; cd $E; source tools/env.sh
CH=${CH:-g}; n=student-S1-$CH-distill-v2; mkdir -p ckpt/$n
T=ckpt/$n/teacher_frozen.pt
if [ ! -f $T ]; then cp ckpt/teacher-s-v1/best.pt $T.tmp && mv $T.tmp $T; fi
$PY -c "import torch;s=torch.load('$T',map_location='cpu',weights_only=True)['step'];print('teacher step',s);assert s>=1000" || exit 2
[ -f student/configs/student-S1-main-$CH-distill-v2.yaml ] || python3 student/make_distill_cfg.py $CH $E/$T
bash student/run_student.sh student/configs/student-S1-main-$CH-distill-v2.yaml 12 --hard-minutes 15
grep -q "\[done\] step 6000/6000" logs/train-student-S1-main-$CH-distill-v2.log && touch ckpt/$n/.done
