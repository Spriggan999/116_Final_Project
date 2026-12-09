#!/usr/bin/env bash
# usage: sbx.sh WASM [zips...]  -> runs sandbox_eval into /var/tmp/lf-94445/sbx, log in sbx/<tag>.log
W=$1; shift; tag=$(basename $W .wasm)
Z="$@"; [ -z "$Z" ] && Z="/var/tmp/realism-94445/s3real/keepzips/*.zip /var/tmp/realism-94445/real/eps/euroc-mh/*.zip /var/tmp/realism-94445/fuelzips/zips/*.zip"
cd /home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches
/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python msckf/sandbox_eval.py $W $Z --workers 4 --out /var/tmp/lf-94445/sbx > /var/tmp/lf-94445/sbx/$tag.log 2>&1
