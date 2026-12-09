#!/usr/bin/env bash
cd /var/tmp/realism-94445/hix
while pgrep -f 'batch[245678][.]sh' > /dev/null; do sleep 5; done
run() { [ -s res/$1.txt ] && grep -q ALL res/$1.txt && return; echo "$(date +%H:%M) $1 $(./ev.sh "$1" "$2")" >> batch.log; }
runx() { [ -s res/X_$1.txt ] && grep -q ALL res/X_$1.txt && return; echo "$(date +%H:%M) X_$1 $(./ev2.sh "$1")" >> batch.log; }
echo "$(date +%H:%M) shrink m1_mf0 $(./diag1.sh mf0 '-DVP_MARGF=0')" >> batch.log
run mf0 "-DVP_MARGF=0"
runx mf0
