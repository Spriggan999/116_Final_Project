#!/usr/bin/env bash
# after g-v2: distillation (g, output+feature+scale-invariant+temporal) then the deferred mix2 colour run. Resumable.
# relaunch: systemd-run --user --scope tmux -L persistent new -d -s enc-student-q3 'bash /var/tmp/realism-94445/enc/student/queue_v3.sh'
E=/var/tmp/realism-94445/enc; cd $E
until [ -f ckpt/student-S1-g-v2/.done ] && ! tmux -L persistent has-session -t enc-student-train 2>/dev/null; do sleep 30; done
[ -f ckpt/student-S1-g-distill-v2/.done ] || CH=g bash student/queue_distill.sh
[ -f ckpt/student-S1-g-distill-v2/.done ] || exit 1
if grep -q DEFERRED ckpt/student-S1-mix2-v2/SKIPPED.txt 2>/dev/null; then rm -f ckpt/student-S1-mix2-v2/.done ckpt/student-S1-mix2-v2/SKIPPED.txt; fi
CHANS=mix2 bash student/queue_v2.sh
