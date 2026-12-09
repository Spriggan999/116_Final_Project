#!/usr/bin/env bash
# second room renderer: screened HSSD houses (oRMS >= 3) in REVERSE screen order, skipping any house another job started (gen log exists)
source /var/tmp/realism-94445/proxy/tools/lib.sh
while true; do
  sdone=$(grep -c "SCREEN DONE" $X/logs/screen_end.txt 2>/dev/null || echo 0)
  for h in $(awk '$4 >= 3.0 {print $1}' $X/screen_stats.txt | tac); do
    [ -f $X/logs/gen_s5-room-$h.log ] && continue
    i=$(grep -n "^$h\$" $X/hssd_list.txt | cut -d: -f1)
    if [ $((i % 2)) -eq 0 ]; then t1=xfast; e1="CONNECTION_DISTANCE=8.0"; t2=hard; e2="CONNECTION_DISTANCE=12.0"
    else t1=hard; e1="CONNECTION_DISTANCE=12.0"; t2=xfast; e2="CONNECTION_DISTANCE=8.0"; fi
    sd=$(( $(echo -n $h | cksum | cut -d' ' -f1) % 100000 ))
    one s5-room $h $t1 "" $((600000 + 2 * sd)) "$e1"
    one s5-room-y $h $t2 "3.14159,0" $((600001 + 2 * sd)) "$e2"
  done
  [ "$sdone" -ge 3 ] && break; sleep 60
done
echo "=== ROOMS2 DONE $(date)"
