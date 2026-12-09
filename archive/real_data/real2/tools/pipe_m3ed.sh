#!/usr/bin/env bash
# M3ED Falcon: convert selected sequences straight from S3 (range reads). Resumable: finished episodes are skipped by the converter.
R=/var/tmp/realism-94445/real2; PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
for s in ${@:-falcon_forest_into_forest_1 falcon_forest_into_forest_2 falcon_indoor_flight_2}; do
  echo "=== $(date) $s"; $PY -u -I $R/tools/convert_m3ed.py $s 2>&1 | grep -v -i warning
done
echo "=== M3ED DONE $(date)"
