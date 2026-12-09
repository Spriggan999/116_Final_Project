#!/bin/bash
# fuel.sh TAG WASM [feedlist]: per-frame fuel (fuelprof = sandbox fuel) -> hik/fuel/TAG/<feed>.npy ; resumable
H=/var/tmp/realism-94445/hik; P=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
mkdir -p $H/fuel/$1; cat ${3:-/var/tmp/realism-94445/fuelwork/r2/fitfeeds.txt} | xargs -P ${J:-4} -I{} $P /var/tmp/realism-94445/fuelwork/r2/fp1.py $2 $H/fuel/$1 {}
echo done > $H/fuel/$1/DONE
