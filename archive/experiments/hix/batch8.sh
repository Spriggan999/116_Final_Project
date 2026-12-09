#!/usr/bin/env bash
cd /var/tmp/realism-94445/hix
while pgrep -f 'batch[24567][.]sh' > /dev/null; do sleep 5; done
runx() { [ -s res/X_$1.txt ] && grep -q ALL res/X_$1.txt && return; echo "$(date +%H:%M) X_$1 $(./ev2.sh "$1")" >> batch.log; }
runx os101
runx vpweak
