#!/usr/bin/env bash
cd /var/tmp/realism-94445/hix
run() { [ -s res/$1.txt ] && grep -q ALL res/$1.txt && return; echo "$(date +%H:%M) $1 $(./ev.sh "$1" "$2")" >> batch.log; }
run ctr75 "-DVP_CTR=75"
run ctr50 "-DVP_CTR=50"
run ctr90 "-DVP_CTR=90"
run os101 "-DOUT_SCALE=1.01"
run os102 "-DOUT_SCALE=1.02"
