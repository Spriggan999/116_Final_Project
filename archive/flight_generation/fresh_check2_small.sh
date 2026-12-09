#!/usr/bin/env bash
# fresh-house check: generate one house, score 3 models in the sandbox, delete the zips (disk is tight)
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
P=/var/tmp/novel-approaches-94445/private
NA=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches
G=/var/tmp/novel-approaches-94445/fresh_gen2; R=/var/tmp/novel-approaches-94445/fresh_res2; mkdir -p $G $R
export VIOBENCH_SPOOL=/var/tmp/novel-approaches-94445/scratch/spool_fresh GEN_SPOOL=/var/tmp/novel-approaches-94445/scratch/spool_fresh
score() { set=$1; h=$2; d=$3
  for m in vins vins_lite vins_ultra router_dpn; do
    $PY $NA/msckf/sandbox_eval.py /var/tmp/novel-approaches-94445/fresh_bins/$m.wasm $d/*.zip --workers 8 --out $R/$m/$set-$h > $R/$m/$set-$h.log 2>&1
  done; rm -rf $d; }
one() { set=$1; h=$2; shift 2; d=$G/$set-$h; [ -f $R/router_dpn/$set-$h.log ] && return; rm -rf $d; mkdir -p $d $R/vins $R/vins_lite $R/vins_ultra $R/router_dpn
  echo "=== $(date +%T) $set $h"
  case $set in
    normal) timeout -k 10 1500 $PY $P/gen_normal2.py $d $((31000 + h)) 2 ProcTHOR-Train-$h ;;
    agile)  GEN_OUT_ROOT=$d timeout -k 10 1500 $PY $P/gen_agile2.py x hard 2.5 $((32000 + h)) 2 ProcTHOR-Train-$h && mv $d/x/*.zip $d/ ;;
    hard|noisy) timeout -k 10 1500 $PY $P/gen_level.py $d $((33000 + h)) 2 ProcTHOR-Train-$h $set ;;
  esac || echo "=== SKIPPED $set $h"
  ls $d/*.zip >/dev/null 2>&1 && score $set $h $d; }
for h in 34 35 36 37; do one normal $h; done
for h in 44 45 46 47; do one agile $h; done
for h in 54 55; do one hard $h; done
for h in 56 57; do one noisy $h; done
echo "=== ALL DONE $(date +%T)"
