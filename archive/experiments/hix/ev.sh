#!/usr/bin/env bash
# ev.sh NAME "FLAGS added to every member" [sets...]  -> builds host_vhix_NAME (5 e5_k members + FLAGS), host-evals vs ref on dev
B=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
name=$1; X=$2; shift 2
sets=${@:-s3-dev s3-warehouse-dev s3-forest-dev agile-hard-dev agile-xfast-dev normal-dev}
S3="-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2"
cd $B/vins_hix
[ -x /tmp/learned-94445/bin/host_vhix_$name ] || ./build_k.sh host $name "$S3 $X" "$S3 -DMAX_FEATS=40 $X" "$S3 -DSIG_PX=0.8 $X" "$S3 -DWIN=13 $X" "$S3 -DDPF_Z0=2.6 $X" > /dev/null
$PY $B/hosttools/hosteval.py /tmp/learned-94445/bin/host_vhix_$name --ref /tmp/learned-94445/bin/host_vhik_vfy_e5k --sets $sets --workers ${W:-6} > /var/tmp/realism-94445/hix/res/$name.txt 2>&1
tail -1 /var/tmp/realism-94445/hix/res/$name.txt
