#!/usr/bin/env bash
# ev.sh NAME "FLAGS added to every member" GROUP(dev|X|Y|test|e2dev|...)  -> builds host_vhiy_NAME (5 os101 members + FLAGS), hosteval vs ref
B=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
REF=${REF:-/tmp/learned-94445/bin/host_vhix_vfy_os}
name=$1; X=$2; g=${3:-dev}
S3="-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2"; O="-DOUT_SCALE=1.01"
FE=/tmp/learned-94445/feeds
case $g in
  dev) sets="s3-dev s3-warehouse-dev s3-forest-dev agile-hard-dev agile-xfast-dev normal-dev";;
  X) sets="normal-dev2 $(ls $FE | grep '^rd-' | tr '\n' ' ')";;
  Y) sets="train-hard train-med train-xfast bias3-xfast bias3-xxfast hssd3";;
  test) sets="s3-test s3-warehouse-test s3-forest-test s4-warehouse s4-forest agile-hard-test agile-xfast-test fresh-hard fresh-xfast heldout test2-hard test2-xfast";;
  slow) sets="normal-dev normal-dev2";;
  windyrt) sets="rt-room-Lwindy rt-warehouse-Lwindy";;
  rt) sets="rt-forest-hard rt-forest-Ldefault rt-forest-Lextreme rt-forest-Lfast rt-forest-Lfaster rt-forest-Lhard rt-forest-Lnoisy rt-forest-xfast rt-room-hard rt-room-Ldefault rt-room-Lextreme rt-room-Lfast rt-room-Lfaster rt-room-Lhard rt-room-Lnoisy rt-room-Lwindy rt-room-xfast rt-warehouse-hard rt-warehouse-Ldefault rt-warehouse-Lfast rt-warehouse-Lfaster rt-warehouse-Lhard rt-warehouse-Lnoisy rt-warehouse-Lwindy rt-warehouse-xfast euroc-mh";;
  S) sets="normal-dev normal-dev2 rd-forestig-Lnoisy rd-forest-Ldefault rd-forest-Lextreme rd-forest-Lnoisy rd-forest-Lwindy rd-room-Ldefault rd-room-Lextreme rd-room-Lnoisy rd-room-Lwindy rd-warehouse-Ldefault rd-warehouse-Lextreme rd-warehouse-Lwindy hssd3";;
esac
cd $B/vins_hiy
[ -z "$ENS_RT" ] && unset ENS_RT
if [ ! -x /tmp/learned-94445/bin/host_vhiy_$name ]; then
 if [ -n "$E2" ]; then   # second independent ensemble (as vins_hix ev_e2.sh) + OUT_SCALE
  ./build_k.sh host $name "$S3 -DDPF_SIG=2.4 $O $X" "$S3 -DKF_PAR=0.025 $O $X" "$S3 -DOUT_PX=1.8 $O $X" "$S3 -DVPRIOR_SIG=4.0 $O $X" "$S3 -DPIPE_CAP=1.30e6 $O $X" > /dev/null || { echo BUILD FAIL; exit 1; }
 else
  ./build_k.sh host $name "$S3 $O $X" "$S3 -DMAX_FEATS=40 $O $X" "$S3 -DSIG_PX=0.8 $O $X" "$S3 -DWIN=13 $O $X" "$S3 -DDPF_Z0=2.6 $O $X" > /dev/null || { echo BUILD FAIL; exit 1; }
 fi
fi
$PY $B/hosttools/hosteval.py /tmp/learned-94445/bin/host_vhiy_$name --ref $REF --sets $sets --workers ${W:-6} > /var/tmp/realism-94445/hiy/res/${g}_$name.txt 2>&1
tail -1 /var/tmp/realism-94445/hiy/res/${g}_$name.txt
