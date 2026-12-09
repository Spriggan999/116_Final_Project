#!/usr/bin/env bash
# integer-network evaluation of a student checkpoint on its config's snapshot (val + held-out), with baselines; no probes.
#   bash student/eval_ckpt.sh ckpt/student-S1-g-v2/last.pt [OUT.json]
set -u
E=/var/tmp/realism-94445/enc; cd "$E"; export PYTHONPATH="${PYTHONPATH:-}"; source tools/env.sh
export PYTHONPATH="$E/pydeps:$E:$PYTHONPATH" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 STUDENT_INT=1
CK=$1; OUT=${2:-${CK%.pt}_report_integer.json}
[ -f "$OUT" ] && python3 -c "import json,sys; sys.exit(0 if json.load(open('$OUT')).get('complete') else 1)" && { echo "exists $OUT"; exit 0; }
flock "$E/gpu.lock" "$PY" student/train_student.py eval --ckpt "$CK" --splits val,heldout --max-batches 24 --baselines --out "$OUT" data.workers=3 data.batch_size=16 >> student/logs/eval-$(basename $(dirname $CK))-$(basename $CK .pt).log 2>&1
