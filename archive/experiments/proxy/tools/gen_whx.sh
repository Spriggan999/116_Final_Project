#!/usr/bin/env bash
# extra warehouse variants (nose-first only): s5-warehouse-h = huge empty hall (S5_HUGE, seeds 5301..), xfast default roadmap;
# s5-warehouse-m = v1 size ranges (S5_V1, seeds 5401..), xxfast default roadmap (path ~65-80 m at oRMS ~9 like s3-wh).
source /var/tmp/realism-94445/proxy/tools/lib.sh
for k in $(seq 1 8); do
  s=$((5300 + k)); g=/dev/shm/proxy/scenes/warehouse-$s-000.glb; [ -f $g ] || S5_HUGE=1 $PY $X/tools/scenegen_s5.py /dev/shm/proxy/scenes --kind warehouse --count 1 --seed $s >> $X/logs/scenes.txt
  one s5-warehouse-h $g $([ $((k % 2)) -eq 0 ] && echo xfast || echo xxfast) "" $((52000 + 2 * s))
  s=$((5400 + k)); g=/dev/shm/proxy/scenes/warehouse-$s-000.glb; [ -f $g ] || S5_V1=1 $PY $X/tools/scenegen_s5.py /dev/shm/proxy/scenes --kind warehouse --count 1 --seed $s >> $X/logs/scenes.txt
  one s5-warehouse-m $g xxfast "" $((52000 + 2 * s))
done
echo "=== WHX DONE $(date)"
