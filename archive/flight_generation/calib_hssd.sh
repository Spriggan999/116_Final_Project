#!/usr/bin/env bash
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
G=/var/tmp/novel-approaches-94445/private/gen_stage3_glb.py
export GEN_OUT_ROOT=/dev/shm/s3/cal GEN_SPOOL=/dev/shm/s3/spool_cal
mkdir -p $GEN_SPOOL
for s in 104348133_171513054 107734146_175999971 108294897_176710602 103997424_171030444 107734119_175999932 107734449_176000403; do
  echo "=== $(date) $s"; timeout -k 10 1500 $PY $G H xfast 2.5 46000 2 $s 2>&1 | grep -E "steps \(|rror"; rm -rf $GEN_SPOOL/*
done
echo "=== ALL DONE"
