#!/usr/bin/env bash
# fpall.sh WASM -> fast fuel over all s3 feeds + real-sim feeds + fuel-zip feed (summary line only in fp/<tag>.txt)
W=$1; tag=$(basename $W .wasm); shift
/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python /var/tmp/lf-94445/fuelprof.py $W /tmp/learned-94445/feeds/s3-*/* /var/tmp/realism-94445/s3real/feeds/*/* /var/tmp/lf-94445/feedchk/* "$@" > /var/tmp/lf-94445/fp/$tag.txt 2>&1
tail -1 /var/tmp/lf-94445/fp/$tag.txt
