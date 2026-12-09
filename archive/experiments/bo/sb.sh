#!/bin/bash
# sb.sh WASM...: official sandbox over the 19 local fuel episodes (6 fuelzips + 4 s3real keepzips + 9 EuRoC MH), resumable
W=/var/tmp/realism-94445/bo; P=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
cd /home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/msckf
for w in "$@"; do
  tag=$(basename $w .wasm); todo=""
  for z in /var/tmp/realism-94445/fuelzips/zips/*.zip /var/tmp/realism-94445/s3real/keepzips/*.zip /var/tmp/realism-94445/real/eps/euroc-mh/*.zip; do
    [ -f $W/sb/$tag/$(basename $z .zip)/fuel.npy ] || todo="$todo $z"; done
  [ -n "$todo" ] && $P sandbox_eval.py $w $todo --workers ${WORKERS:-4} --out $W/sb > $W/sblog_$tag.txt 2>&1
  $P /var/tmp/realism-94445/bo/summ.py $tag > $W/sum_$tag.txt 2>&1
done
