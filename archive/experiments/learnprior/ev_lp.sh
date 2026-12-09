#!/usr/bin/env bash
# ev_lp.sh ens|one NAME "FLAGS added to every member" SETS...  -> build host_vlp_NAME, hosteval vs reference -> res/NAME.txt
B=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
kind=$1; name=$2; X=$3; shift 3
S3="-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2"; O="-DOUT_SCALE=1.01"
cd $B/vins_lp
if [ ! -x /tmp/learned-94445/bin/host_vlp_$name ]; then
  if [ $kind = ens ]; then ./build_k.sh host $name "$S3 $O $X" "$S3 -DMAX_FEATS=40 $O $X" "$S3 -DSIG_PX=0.8 $O $X" "$S3 -DWIN=13 $O $X" "$S3 -DDPF_Z0=2.6 $O $X" > /dev/null
  else ./build_k.sh host $name "$S3 $O $X" > /dev/null; fi
fi
REF=${REF:-$([ $kind = ens ] && echo /tmp/learned-94445/bin/host_vhix_vfy_os || echo /tmp/learned-94445/bin/host_vlp_m0)}
$PY $B/hosttools/hosteval.py /tmp/learned-94445/bin/host_vlp_$name --ref $REF --sets "$@" --workers ${W:-6} > /var/tmp/realism-94445/learnprior/res/$name.txt 2>&1
tail -1 /var/tmp/realism-94445/learnprior/res/$name.txt
