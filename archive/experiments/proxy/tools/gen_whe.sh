#!/usr/bin/env bash
# s5 'large empty warehouse' variant (S5_EMPTY=1, seeds 5201..): set s5-warehouse-e (nose) / s5-warehouse-e-y (decoupled yaw)
source /var/tmp/realism-94445/proxy/tools/lib.sh
a=${1:-1}; b=${2:-12}
for k in $(seq $a $b); do s=$((5200 + k))
  g=/dev/shm/proxy/scenes/warehouse-$s-000.glb; [ -f $g ] || S5_EMPTY=1 $PY $X/tools/scenegen_s5.py /dev/shm/proxy/scenes --kind warehouse --count 1 --seed $s >> $X/logs/scenes.txt
  if [ $((k % 2)) -eq 0 ]; then t1=xfast; e1="CONNECTION_DISTANCE=8.0"; t2=hard; e2="CONNECTION_DISTANCE=12.0"
  else t1=hard; e1="CONNECTION_DISTANCE=12.0"; t2=xfast; e2="CONNECTION_DISTANCE=8.0"; fi
  one s5-warehouse-e $g $t1 "" $((52000 + 2 * s)) "$e1"
  one s5-warehouse-e-y $g $t2 "3.14159,0" $((52001 + 2 * s)) "$e2"
done
echo "=== WHE DONE $(date)"
