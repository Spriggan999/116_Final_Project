#!/usr/bin/env bash
# sbx.sh WASM... : official sandbox on the 6 fuelzips -> sbx_NAME.txt
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
S=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/msckf/sandbox_eval.py
cd /var/tmp/realism-94445/cheap3
for w in "$@"; do n=$(basename $w .wasm); [ -s sbx_$n.txt ] && grep -q MEAN sbx_$n.txt && continue
  $PY $S $w /var/tmp/realism-94445/fuelzips/zips/*.zip --workers 3 --out /var/tmp/realism-94445/cheap3/sbxout/$n > sbx_$n.tmp 2>&1 && \mv -f sbx_$n.tmp sbx_$n.txt
done
