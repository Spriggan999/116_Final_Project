#!/usr/bin/env bash
# Idempotent relaunch of encstudent tmux jobs (called by enc/relaunch_all.sh after a logout). Skips sessions that exist
# and jobs whose work is finished. Keep in sync with PROGRESS_encstudent.txt.
E=/var/tmp/realism-94445/enc
cd $E
have() { tmux -L persistent has-session -t "$1" 2>/dev/null; }
start() {   # NAME CMD
  if have "$1"; then echo "student relaunch: $1 running"; return; fi
  systemd-run --user --scope -q tmux -L persistent new -d -s "$1" "$2" && echo "student relaunch: started $1"
}
done_() { [ -f "ckpt/$1/.done" ]; }
complete_() { python3 -c "import json,sys; sys.exit(0 if json.load(open('$1')).get('complete') else 1)" 2>/dev/null; }

# S1 green distillation (queue_v3.sh; mix2 is held by a PAUSED marker, so q3 ends after the distillation)
if ! done_ student-S1-g-distill-v2; then
  start enc-student-q3 "bash $E/student/queue_v3.sh"
fi
# everything after it (honours the coordinator's GPU pause via gpu_pause_wait.sh): S1 distill eval, S2 distill, mix2, their evals
if ! done_ student-S2-g-distill-v2 || ! done_ student-S1-mix2-v2 || grep -q PAUSED ckpt/student-S1-mix2-v2/SKIPPED.txt 2>/dev/null \
   || ! complete_ ckpt/student-S1-g-distill-v2/last_report_integer.json || ! complete_ ckpt/student-S2-g-distill-v2/last_report_integer.json \
   || ! complete_ ckpt/student-S1-mix2-v2/last_report_integer.json; then
  start enc-student-resume "bash $E/student/gpu_resume.sh"
fi
exit 0
