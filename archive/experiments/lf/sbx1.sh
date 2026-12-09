#!/usr/bin/env bash
# sbx1.sh WASM : official sandbox, one call per zip (resumable: skips zips with fuel.npy), 4 in parallel
W=$1; tag=$(basename $W .wasm)
ls /var/tmp/realism-94445/fuelzips/zips/*.zip /var/tmp/realism-94445/s3real/keepzips/*.zip /var/tmp/realism-94445/real/eps/euroc-mh/*.zip | while read z; do
  s=$(basename $z .zip); [ -f /var/tmp/lf-94445/sbx/$tag/$s/fuel.npy ] || echo $z; done | \
  xargs -P 4 -I{} sh -c "cd /home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches && /home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python msckf/sandbox_eval.py $W {} --workers 1 --out /var/tmp/lf-94445/sbx >> /var/tmp/lf-94445/sbx/$tag.log1 2>&1"
