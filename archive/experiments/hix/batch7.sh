#!/usr/bin/env bash
cd /var/tmp/realism-94445/hix
while pgrep -f 'batch[2456][.]sh' > /dev/null; do sleep 5; done
run() { [ -s res/$1.txt ] && grep -q ALL res/$1.txt && return; echo "$(date +%H:%M) $1 $(./ev.sh "$1" "$2")" >> batch.log; }
run mapz20 "-DMAP_ZMAX=20.0"
