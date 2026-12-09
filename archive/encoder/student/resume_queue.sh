#!/usr/bin/env bash
# Resume plumbing runs only after scene-disjoint MAIN data has its first usable release.
# One bounded GPU turn per student; return3 yields, return4 is an intentional stop.
set -u
E=/var/tmp/realism-94445/enc
cd "$E"
export PYTHONPATH="${PYTHONPATH:-}"
source tools/env.sh
export PYTHONPATH="$E/pydeps:$E:$PYTHONPATH" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
while [ ! -f data/MAIN_READY.json ]; do sleep 20; done
printf '%s MAIN ready; student smoke queue resumes\n' "$(date -Iseconds)" >> student/logs/resume_queue.log
while true; do
  unfinished=0
  for size in S0 S1 S2; do
    name="student-${size}-v0r"
    [ -f "ckpt/$name/.done" ] && continue
    unfinished=1
    if [ -f "ckpt/$name/STOP" ]; then
      printf '%s STOP marker blocks %s\n' "$(date -Iseconds)" "$name" >> student/logs/resume_queue.log
      exit 4
    fi
    flock "$E/gpu.lock" "$PY" student/train_student.py train --config student/configs/student-smoke.yaml --max-minutes 15 --hard-minutes 16 "name=$name" "model.student=$size" data.workers=3 train.val_batches=4 train.ckpt_minutes=1 >> "logs/train-$name.log" 2>&1
    rc=$?
    printf '%s %s exit=%s\n' "$(date -Iseconds)" "$name" "$rc" >> student/logs/resume_queue.log
    case "$rc" in
      0) touch "ckpt/$name/.done" ;;
      3) : ;;
      *) exit "$rc" ;;
    esac
    sleep 15
  done
  [ "$unfinished" = 1 ] || break
done
