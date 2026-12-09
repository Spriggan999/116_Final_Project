#!/usr/bin/env bash
cd /var/tmp/realism-94445/hix
while pgrep -f 'batch[245][.]sh' > /dev/null; do sleep 5; done
run() { [ -s res/$1.txt ] && grep -q ALL res/$1.txt && return; echo "$(date +%H:%M) $1 $(./ev.sh "$1" "$2")" >> batch.log; }
run ctr75os "-DVP_CTR=75 -DOUT_SCALE=1.01"
