#!/usr/bin/env bash
# drive.sh LIST BASEFLAGS_FILE : sw.sh for each NAME|FLAGS line not yet in sweep.txt
cd /var/tmp/realism-94445/goats; B="$(cat $2)"
while IFS='|' read -r n x; do [ -z "$n" ] && continue; grep -q "^$n " sweep.txt 2>/dev/null && continue; ./sw.sh "$n" solution.cpp "$B $x"; done < "$1"
echo ALLDONE $1 >> logs/drive.txt
