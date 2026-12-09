#!/usr/bin/env bash
source /var/tmp/realism-94445/proxy/tools/lib.sh
part=$1; np=$2; a=$3; b=$4
for k in $(seq $a $b); do [ $((k % np)) -eq $part ] || continue; s=$((5100 + k)); g=/dev/shm/proxy/scenes/forest-$s-000.glb
  [ -f $g ] || $PY $X/tools/scenegen_s5.py /dev/shm/proxy/scenes --kind forest --count 1 --seed $s >> $X/logs/scenes.txt
  if [ $((k % 2)) -eq 0 ]; then t1=xfast; e1="CONNECTION_DISTANCE=8.0"; t2=hard; e2="CONNECTION_DISTANCE=12.0"
  else t1=hard; e1="CONNECTION_DISTANCE=12.0"; t2=xfast; e2="CONNECTION_DISTANCE=8.0"; fi
  one s5-forest $g $t1 "" $((52000 + 2 * s)) "$e1"; one s5-forest-y $g $t2 "3.14159,0" $((52001 + 2 * s)) "$e2"
done; echo "=== FO DONE $part $(date)"
