#!/usr/bin/env bash
# speed/extent calibration of autopilot planner settings (one house, 2 flights per config)
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
G=/var/tmp/novel-approaches-94445/private/gen_stage3_glb.py
export GEN_OUT_ROOT=/dev/shm/s3/cal GEN_SPOOL=/dev/shm/s3/spool_cal
mkdir -p $GEN_SPOOL
run() { name=$1; extra=$2; scene=$3; echo "=== $(date) $name [$extra] $scene"; GEN_EXTRA="$extra" timeout -k 10 1500 $PY $G $name xfast 2.5 45150 2 $scene 2>&1 | grep -E "wrote|steps \(|rror" ; rm -rf $GEN_SPOOL/*; }
run A "" ProcTHOR-Train-150
run B "CONNECTION_DISTANCE=8.0" ProcTHOR-Train-150
run C "CONNECTION_DISTANCE=8.0;ROADMAP_SPACING=1.5" ProcTHOR-Train-150
run D "CONNECTION_DISTANCE=8.0" 104348160_171513093
echo "=== ALL DONE"
