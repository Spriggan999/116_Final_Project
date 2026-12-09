#!/usr/bin/env bash
# Integer-network accuracy, baselines and frozen-feature probes on the same pinned manifest.
set -u
E=/var/tmp/realism-94445/enc
cd "$E"
export PYTHONPATH="${PYTHONPATH:-}"
source tools/env.sh
export PYTHONPATH="$E/pydeps:$E:$PYTHONPATH" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 STUDENT_INT=1
[ -f ckpt/student-S0-v1/best.pt ] || exit 2
flock "$E/gpu.lock" "$PY" student/train_student.py eval --ckpt ckpt/student-S0-v1/best.pt --splits val,heldout --max-batches 24 --baselines --probes --probe-steps 300 --out ckpt/student-S0-v1/report_integer.json data.workers=2 data.batch_size=16 >> student/logs/eval-main-S0-v1.log 2>&1
