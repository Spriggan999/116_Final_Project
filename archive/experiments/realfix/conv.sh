#!/usr/bin/env bash
# extra M3ED Falcon sequences -> realfix/feeds/m3x (resumable: converter skips finished episodes); at most 2 pieces per sequence
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
for s in falcon_forest_into_forest_3 falcon_forest_into_forest_4 falcon_forest_road_1 falcon_outdoor_day_penno_trees falcon_forest_road_2; do
  for i in 0 1; do
    [ $(df --output=avail -BG / | tail -1 | tr -dc 0-9) -lt 10 ] && { echo "disk low, stop"; exit 0; }
    echo "=== $(date) $s $i"; $PY -u -I /var/tmp/realism-94445/real2/tools/convert_m3ed.py $s --only $i --feeds /var/tmp/realism-94445/realfix/feeds/m3x 2>&1 | grep -v -i warning | tail -5
  done
done
echo "=== CONV DONE $(date)"
