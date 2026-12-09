#!/usr/bin/env bash
# fresh-house check: generate one house, score 3 models in the sandbox, delete the zips (disk is tight)
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
P=/var/tmp/novel-approaches-94445/private
NA=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches
G=/var/tmp/novel-approaches-94445/fresh_gen; R=/var/tmp/novel-approaches-94445/fresh_res; mkdir -p $G $R
export VIOBENCH_SPOOL=/var/tmp/novel-approaches-94445/scratch/spool_fresh GEN_SPOOL=/var/tmp/novel-approaches-94445/scratch/spool_fresh
score() { set=$1; h=$2; d=$3
  for m in router_lite2 router_dpn router_dp2n; do
    $PY $NA/msckf/sandbox_eval.py $NA/wasm/$m.wasm $d/*.zip --workers 8 --out $R/$m/$set-$h > $R/$m/$set-$h.log 2>&1
  done; rm -rf $d; }
one() { set=$1; h=$2; shift 2; d=$G/$set-$h; [ -f $R/router_dp2n/$set-$h.log ] && return; rm -rf $d; mkdir -p $d $R/router_lite2 $R/router_dpn $R/router_dp2n
  echo "=== $(date +%T) $set $h"
  case $set in
    normal) timeout -k 10 1500 $PY $P/gen_normal2.py $d $((21000 + h)) 4 ProcTHOR-Train-$h ;;
    agile)  GEN_OUT_ROOT=$d timeout -k 10 1500 $PY $P/gen_agile2.py x hard 2.5 $((22000 + h)) 4 ProcTHOR-Train-$h && mv $d/x/*.zip $d/ ;;
    hard|noisy) timeout -k 10 1500 $PY $P/gen_level.py $d $((23000 + h)) 4 ProcTHOR-Train-$h $set ;;
  esac || echo "=== SKIPPED $set $h"
  ls $d/*.zip >/dev/null 2>&1 && score $set $h $d; }
for h in 30 31 32 33; do one normal $h; done
for h in 40 41 42 43; do one agile $h; done
for h in 50 51; do one hard $h; done
for h in 52 53; do one noisy $h; done
echo "=== ALL DONE $(date +%T)"
