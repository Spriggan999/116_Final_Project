#!/usr/bin/env bash
set -u
E=/var/tmp/realism-94445/enc
cd "$E"
export PYTHONPATH="${PYTHONPATH:-}"
source tools/env.sh
export PYTHONPATH="$E/pydeps:$E:$PYTHONPATH" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
# Initial teacher comparison has priority; its JSON is written incrementally.
while ! python3 -c 'import json; assert json.load(open("ckpt/teacher-s-v0/report_main.json")).get("complete") is True' 2>/dev/null; do sleep 15; done
# A first teacher main training turn gets priority too.
while [ ! -f ckpt/teacher-s-v1/last.pt ]; do sleep 15; done
for retry in 1 2 3; do
  python3 - <<'PY'
from pathlib import Path
import hashlib,json
p=Path('data/index/main-snapshot-63ce6579377511fb.json')
assert hashlib.sha256(p.read_bytes()).hexdigest()=='63ce6579377511fbbbee98bc2c3f2f4a97c7f736e24dfe9919baae39b54fefe9'
PY
  [ $? -eq 0 ] || exit 2
  flock "$E/gpu.lock" "$PY" student/train_student.py train --config student/configs/student-S0-main-v1.yaml --max-minutes 8 --hard-minutes 9 >> logs/train-student-S0-main-v1.log 2>&1
  rc=$?
  printf '%s S0-main turn exit=%s\n' "$(date -Iseconds)" "$rc" >> student/logs/main_gate.log
  case "$rc" in 0) touch ckpt/student-S0-v1/.done; exit 0 ;; 3) sleep 15 ;; *) exit "$rc" ;; esac
done
exit 3
