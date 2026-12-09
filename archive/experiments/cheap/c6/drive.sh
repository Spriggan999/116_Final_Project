#!/usr/bin/env bash
# drive.sh LIST : run var.sh for each NAME|FLAGS line not yet in sweep.txt (resumable)
cd /var/tmp/realism-94445/cheap/c6
while IFS='|' read -r n x; do [ -z "$n" ] && continue; grep -q "^$n |" sweep.txt 2>/dev/null && continue; ./var.sh "$n" "$x"; done < "$1"
echo ALLDONE $1 >> logs/drive.txt
