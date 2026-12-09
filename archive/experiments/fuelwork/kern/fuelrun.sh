#!/bin/bash
# fuelrun.sh TAG WASM : per-frame fuel on r2/fitfeeds.txt -> kern/fuel/TAG/<feed>.npy
K=/var/tmp/realism-94445/fuelwork/kern; P=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
mkdir -p $K/fuel/$1; cat /var/tmp/realism-94445/fuelwork/r2/fitfeeds.txt | xargs -P ${J:-4} -I{} $P /var/tmp/realism-94445/fuelwork/r2/fp1.py $2 $K/fuel/$1 {}
echo done > $K/fuel/$1/DONE
