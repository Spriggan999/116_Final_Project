#!/usr/bin/env bash
# s5 rooms: HSSD houses whose IMU-only screen gives origin-RMS >= 3 m (screen_stats.txt, polled), + large ProcTHOR 8 135 5 9 13.
# per house 2 flights: nose-first (s5-room) and decoupled yaw (s5-room-y); tiers xfast+CD8 / hard+CD12 alternate. Resumable.
source /var/tmp/realism-94445/proxy/tools/lib.sh
part=$1; np=$2
fly() { local h=$1 k=$2
  if [ $((k % 2)) -eq 0 ]; then t1=xfast; e1="CONNECTION_DISTANCE=8.0"; t2=hard; e2="CONNECTION_DISTANCE=12.0"
  else t1=hard; e1="CONNECTION_DISTANCE=12.0"; t2=xfast; e2="CONNECTION_DISTANCE=8.0"; fi
  local sd=$(( $(echo -n $h | cksum | cut -d' ' -f1) % 100000 ))
  one s5-room $h $t1 "" $((600000 + 2 * sd)) "$e1"
  one s5-room-y $h $t2 "3.14159,0" $((600001 + 2 * sd)) "$e2"; }
k=0
for h in ProcTHOR-Train-8 ProcTHOR-Train-135 ProcTHOR-Train-5 ProcTHOR-Train-9 ProcTHOR-Train-13; do k=$((k+1)); [ $((k % np)) -eq $part ] && fly $h $k; done
while true; do
  sdone=$(grep -c "SCREEN DONE" $X/logs/screen_end.txt 2>/dev/null || echo 0)
  for h in $(awk '$4 >= 3.0 {print $1}' $X/screen_stats.txt); do
    i=$(grep -n "^$h\$" $X/hssd_list.txt | cut -d: -f1); [ $((i % np)) -eq $part ] || continue
    [ -f $X/done/s5-room-y--$h ] || [ -f $X/done/s5-room-y--$h.failed ] && continue
    fly $h $i
    find /dev/shm/proxy/scratch/assets -type f -mmin +30 -delete 2>/dev/null
  done
  [ "$sdone" -ge 3 ] && break; sleep 60
done
echo "=== ROOMS DONE $part $(date)"
