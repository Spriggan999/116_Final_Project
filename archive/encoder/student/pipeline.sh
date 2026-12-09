#!/bin/bash
# pipeline.sh NAME [GPU=1] : everything after training for one student checkpoint ckpt/NAME/best.pt
#   1 integer-network evaluation on val + heldout (shared eval.py; tables with ../report.py)      [GPU, under the lock]
#   2 wasm build, bit-exactness on real frames, sandbox fuel (export_wasm.py)                     [CPU]
#   3 side files for the dev feeds from the integer network + depth bias statistics               [GPU, under the lock]
#   4 estimator runs with the pre-registered depth-prior settings, paired comparison              [CPU]
E=/var/tmp/realism-94445/enc; S=$E/student
source $E/tools/env.sh
export PYTHONPATH=$E/pydeps:$E:$PYTHONPATH PYTHONUNBUFFERED=1
N=$1; cd $E; mkdir -p $S/logs
L=$S/logs/pipe_$N.log
STUDENT_INT=1 flock $E/gpu.lock $PY student/train_student.py eval --ckpt ckpt/$N/best.pt --splits val,heldout --max-batches 60 --out ckpt/$N/report_int.json >> $L 2>&1
$PY report.py ckpt/$N/report_int.json --out ckpt/$N/tables_int.md >> $L 2>&1
$PY student/export_wasm.py --ckpt ckpt/$N/best.pt >> $L 2>&1
flock $E/gpu.lock $PY student/export_side.py --ckpt ckpt/$N/best.pt --out $S/side/$N >> $L 2>&1
cd $S
$PY tools/side_stats.py side/$N | tee -a $L
for b in dpf_s30lat4 dpf_s50lat4 dpf_s100lat4 dpf_het4 dpf_het4k2 med4; do
  $PY tools/evalenc.py run bin/host_venc_$b --side side/$N --tag ${N}__$b --workers 10 >> $L 2>&1
done
$PY tools/evalenc.py cmp ref ${N}__dpf_s30lat4 ${N}__dpf_s50lat4 ${N}__dpf_s100lat4 ${N}__dpf_het4 ${N}__dpf_het4k2 ${N}__med4 | tee -a $L
