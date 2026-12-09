#!/bin/bash
# rerun midair_resume.py every 5 min until ALL_DONE or only the 403 sunset-depth file remains (max 48 rounds)
cd /var/tmp/realism-94445/enc; source tools/env.sh
for i in $(seq 1 48); do
  $PY recovery/midair_resume.py >> logs/midair_resume.log 2>&1 && { echo "$(date +%T) ALL_DONE" >> logs/midair_resume.log; exit 0; }
  last=$(grep -E "^NEEDS_RETRY" logs/midair_resume.log | tail -1)
  echo "$(date +%T) round $i: $last" >> logs/midair_resume.log
  [ "$last" = "NEEDS_RETRY 1 files" ] && exit 0
  sleep 300
done
