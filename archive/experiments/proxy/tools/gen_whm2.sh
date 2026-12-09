#!/usr/bin/env bash
# more s5-warehouse-m (v1 size ranges, default roadmap, nose-first): seeds 5409.., tiers xxfast / x3fast alternate
source /var/tmp/realism-94445/proxy/tools/lib.sh
for k in $(seq 27 42); do s=$((5400 + k)); g=/dev/shm/proxy/scenes/warehouse-$s-000.glb
  [ -f $g ] || S5_V1=1 $PY $X/tools/scenegen_s5.py /dev/shm/proxy/scenes --kind warehouse --count 1 --seed $s >> $X/logs/scenes.txt
  one s5-warehouse-m $g $([ $((k % 2)) -eq 0 ] && echo xxfast || echo x3fast) "" $((52000 + 2 * s))
done
echo "=== WHM DONE $(date)"
