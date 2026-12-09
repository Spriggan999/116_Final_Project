#!/usr/bin/env bash
# runq.sh: queue.txt lines "group|name|flags[|E2]" processed sequentially; done.txt markers; resumable. results -> batch.log
cd /var/tmp/realism-94445/hiy
while true; do
  line=$(grep -v '^#' queue.txt | while IFS= read -r l; do [ -z "$l" ] && continue; grep -qxF "$l" done.txt 2>/dev/null || { echo "$l"; break; }; done)
  [ -z "$line" ] && { sleep 10; continue; }
  IFS='|' read -r g name flags e2 rt <<< "$line"
  if [ -n "$e2" ]; then r=$(ENS_RT=$rt E2=1 ./ev.sh "$name" "$flags" "$g"); else r=$(ENS_RT=$rt ./ev.sh "$name" "$flags" "$g"); fi
  echo "$(date +%H:%M) $g $name $r" >> batch.log
  echo "$line" >> done.txt
done
