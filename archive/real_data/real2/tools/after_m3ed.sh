#!/usr/bin/env bash
# wait for pipe_m3ed.sh to finish, then convert forest_up_down (first 120 s only)
R=/var/tmp/realism-94445/real2
while pgrep -f pipe_m3ed.sh >/dev/null; do sleep 20; done
echo "=== $(date) falcon_forest_up_down"
/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python -u -I $R/tools/convert_m3ed.py falcon_forest_up_down --only 0
echo "=== UPDOWN DONE $(date)"
