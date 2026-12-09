#!/usr/bin/env bash
# runq.sh: process queue.txt lines "kind|name|flags" sequentially (kind dev|x|diag|test); done markers in done.txt; resumable
cd /var/tmp/realism-94445/hix
while true; do
  line=$(grep -v '^#' queue.txt | while IFS= read -r l; do grep -qxF "$l" done.txt 2>/dev/null || { echo "$l"; break; }; done)
  [ -z "$line" ] && { sleep 10; continue; }
  IFS='|' read -r kind name flags <<< "$line"
  case $kind in
    dev)  r=$(./ev.sh "$name" "$flags") ;;
    x)    r=$(./ev2.sh "$name") ;;
    y)    r=$(./ev3.sh "$name") ;;
    e2)   r=$(./ev_e2.sh "$name" "$flags") ;;
    diag) r=$(./diag1.sh "$name" "$flags") ;;
    test) ./tev.sh "$name"; r=$(tail -1 res/TEST_$name.txt) ;;
  esac
  echo "$(date +%H:%M) $kind $name $r" >> batch.log
  echo "$line" >> done.txt
done
