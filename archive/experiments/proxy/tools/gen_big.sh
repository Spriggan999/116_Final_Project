#!/usr/bin/env bash
# s5 warehouses + forests: scenegen_s5 (new seeds 5001.. / 5101..), per scene 2 flights: nose-first (set s5-<kind>) and
# decoupled yaw (set s5-<kind>-y, seg +-pi), tiers alternate hard/xfast. Resumable (done markers). Args: PART NPARTS FIRST LAST
source /var/tmp/realism-94445/proxy/tools/lib.sh
part=$1; np=$2; a=${3:-1}; b=${4:-16}
for k in $(seq $a $b); do [ $((k % np)) -eq $part ] || continue
  for kind in warehouse forest; do
    s=$([ $kind = warehouse ] && echo $((5000 + k)) || echo $((5100 + k)))
    g=/dev/shm/proxy/scenes/$kind-$s-000.glb; [ -f $g ] || $PY $X/tools/scenegen_s5.py /dev/shm/proxy/scenes --kind $kind --count 1 --seed $s >> $X/logs/scenes.txt
    if [ $((k % 2)) -eq 0 ]; then t1=xfast; e1="CONNECTION_DISTANCE=8.0"; t2=hard; e2="CONNECTION_DISTANCE=12.0"
    else t1=hard; e1="CONNECTION_DISTANCE=12.0"; t2=xfast; e2="CONNECTION_DISTANCE=8.0"; fi
    one s5-$kind $g $t1 "" $((52000 + 2 * s)) "$e1"
    one s5-$kind-y $g $t2 "3.14159,0" $((52001 + 2 * s)) "$e2"
  done
done
echo "=== BIG DONE $part $(date)"
