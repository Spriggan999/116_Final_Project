#!/bin/bash
# Train only after scene-disjoint main data and the short improved-model smoke gate exist.
set -u
export PYTHONPATH="${PYTHONPATH-}"
E=/var/tmp/realism-94445/enc
cd "$E"
source tools/env.sh
export PYTHONPATH="$E/pydeps:$E:$PYTHONPATH" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
log=logs/teacher-main-watch.log
while [ ! -f data/MAIN_READY.json ]; do sleep 15; done
while ! python3 recovery/teacher_main_snapshot.py >> "$log" 2>&1; do sleep 15; done
snapshot="$E/recovery/main-teacher-v1.json"
echo "$(date -Is) audited immutable snapshot ready" >> "$log"
if ! python3 -c 'import json; r=json.load(open("ckpt/teacher-s-v0/report_main.json")); assert r.get("complete") is True' > /dev/null 2>&1; then
  flock "$E/gpu.lock" "$PY" eval.py --ckpt ckpt/teacher-s-v0/last.pt --splits val,heldout --max-batches 12 --baselines --out ckpt/teacher-s-v0/report_main.json "data.index=$snapshot" data.workers=2 data.batch_size=16 >> logs/eval-teacher-s-v0-main.log 2>&1
  rc=$?
  echo "$(date -Is) main evaluation exit=$rc" >> "$log"
  if [ "$rc" -ne 0 ]; then exit "$rc"; fi
fi
# Gate checkpoint is atomic; do not load while the temporary file is being written.
while ! "$PY" -c 'import torch,math; c=torch.load("ckpt/teacher-s-v0b/last.pt",map_location="cpu",weights_only=True); assert c["step"]>=600 and math.isfinite(c["best"])' > /dev/null 2>&1; do sleep 30; done
if ! "$PY" -c 'import json,math; r=json.loads(open("ckpt/teacher-s-v0b/val_log.jsonl").readlines()[-1]); assert r["step"]>=600 and all(math.isfinite(r[k]) for k in ("rgb/all/flow_epe_valid","rgb/all/depth_absrel_metric","rgb/all/pose_rot_deg"))'; then
  echo "$(date -Is) smoke gate invalid; main training not launched" >> "$log"
  exit 1
fi
echo "$(date -Is) improved teacher smoke gate passed; starting main" >> "$log"
bash run_turn.sh configs/teacher-s-main.yaml 15 "data.index=$snapshot" --hard-minutes 16 >> "$log" 2>&1
