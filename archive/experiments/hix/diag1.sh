#!/usr/bin/env bash
# diag1.sh NAME "FLAGS": single base member (k family) host build + dump dev92 + shrink ratios
B=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
S3="-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2"
cd $B/vins_hix; [ -x /tmp/learned-94445/bin/host_vhix_m1_$1 ] || ./build_k.sh host m1_$1 "$S3 $2" > /dev/null
cd /var/tmp/realism-94445/hix; W=${W:-6} $PY py/dump.py /tmp/learned-94445/bin/host_vhix_m1_$1 s3-dev s3-warehouse-dev s3-forest-dev agile-hard-dev agile-xfast-dev normal-dev >/dev/null
$PY py/shrink.py est/host_vhix_m1_$1 | grep ALL
