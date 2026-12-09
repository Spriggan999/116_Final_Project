#!/usr/bin/env bash
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
P=/var/tmp/novel-approaches-94445/private; O=/var/tmp/realism-94445/fuelzips
export GEN_OUT_ROOT=$O/eps GEN_SPOOL=$O/spool
mkdir -p $O/zips $GEN_SPOOL
run() { name=$1 tier=$2 seed=$3 scene=$4
  ls $O/zips/$name-*.zip >/dev/null 2>&1 && { echo "skip $name"; return; }
  echo "=== $(date) $name"
  timeout -k 10 2400 $PY $P/gen_stage3_glb.py $name $tier 2.5 $seed 2 $scene 2>&1 | grep -E "steps \(|rror"
  for z in $O/eps/$name/*.zip; do [ -f "$z" ] && \mv -f $z $O/zips/$name-$(basename $z); done
  \rm -rf $GEN_SPOOL/* $O/eps/$name
}
run fz-room xfast 71001 ProcTHOR-Train-170
run fz-warehouse hard 71002 /var/tmp/vit-94445/s3scenes/warehouse-109-000.glb
run fz-forest xfast 71003 /var/tmp/vit-94445/s3scenes/forest-109-000.glb
echo "=== ALL DONE $(date)"
