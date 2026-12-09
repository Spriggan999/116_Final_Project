#!/usr/bin/env bash
cd /var/tmp/realism-94445/hix
while pgrep -f 'batch[23][.]sh' > /dev/null; do sleep 5; done
run() { [ -s res/$1.txt ] && grep -q ALL res/$1.txt && return; echo "$(date +%H:%M) $1 $(./ev.sh "$1" "$2")" >> batch.log; }
runx() { [ -s res/X_$1.txt ] && grep -q ALL res/X_$1.txt && return; echo "$(date +%H:%M) X_$1 $(./ev2.sh "$1")" >> batch.log; }
runx ctr75
runx ctr50
runx ctr90
run ctr65 "-DVP_CTR=65"
run ctr80 "-DVP_CTR=80"
runx ctr65
runx ctr80
