#!/usr/bin/env bash
# ev_e2.sh NAME "FLAGS": second, independent ensemble E2 (vins_hi members 6,8,9,12 + a cap variant) with FLAGS in every member;
# host_vhix_e2_NAME, hosteval on dev92 + X + Y (paired vs E2 base built with NAME=base, FLAGS="")
B=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
name=$1; X=$2
S3="-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2"
cd $B/vins_hix
[ -x /tmp/learned-94445/bin/host_vhix_e2_$name ] || ./build_k.sh host e2_$name "$S3 -DDPF_SIG=2.4 $X" "$S3 -DKF_PAR=0.025 $X" "$S3 -DOUT_PX=1.8 $X" "$S3 -DVPRIOR_SIG=4.0 $X" "$S3 -DPIPE_CAP=1.30e6 $X" > /dev/null
$PY $B/hosttools/hosteval.py /tmp/learned-94445/bin/host_vhix_e2_$name --ref /tmp/learned-94445/bin/host_vhik_vfy_e5k --workers ${W:-6} --sets s3-dev s3-warehouse-dev s3-forest-dev agile-hard-dev agile-xfast-dev normal-dev normal-dev2 $(ls /tmp/learned-94445/feeds | grep '^rd-') train-hard train-med train-xfast bias3-xfast bias3-xxfast hssd3 > /var/tmp/realism-94445/hix/res/E2_$name.txt 2>&1
tail -1 /var/tmp/realism-94445/hix/res/E2_$name.txt
