#!/bin/bash
# sb.sh WASM...: sandbox all fuel zips (skip episodes already done), 4 workers; summary in $W/sum_<tag>.txt
W=/var/tmp/realism-94445/fuelwork; P=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
cd /home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/msckf
for w in "$@"; do
  tag=$(basename $w .wasm); todo=""
  for z in /var/tmp/realism-94445/fuelzips/zips/*.zip /var/tmp/realism-94445/s3real/keepzips/*.zip /var/tmp/realism-94445/real/eps/euroc-mh/*.zip; do
    [ -f $W/sb/$tag/$(basename $z .zip)/fuel.npy ] || todo="$todo $z"; done
  [ -n "$todo" ] && $P sandbox_eval.py $w $todo --workers ${WORKERS:-4} --out $W/sb > $W/log_$tag.txt 2>&1
  $P $W/tools/summ.py $tag > $W/sum_$tag.txt
done
