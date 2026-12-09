#!/usr/bin/env bash
cd /var/tmp/realism-94445/learnprior; PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
V=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/vins_lp
D="s3-dev s3-warehouse-dev s3-forest-dev agile-hard-dev agile-xfast-dev normal-dev yaw-dev"
XY="bias3-xfast bias3-xxfast hssd3 normal-dev2 $(cd /tmp/learned-94445/feeds; echo rd-*) train-hard train-med train-xfast"
(cd py; grep -q '"tag": "ya2_w60_ngz"' ../logs/velnet.jsonl || $PY velnet2.py --train train,trainY --val val,valY --tag ya2_w60_ngz --yawaug 1 --dropgz 1 --win 60 --h 64 --steps 30000 | tail -1 | cut -c1-300; $PY export_lvp.py ya2_w60_ngz $V/lvp_ya2_60n.h)
W=6 ./ev_lp.sh ens e_ya60n_ctr "-DLVP=1 -DLVP_HDR=lvp_ya60n.h -DLVP_CTR=1 -DLVP_AXES=0" $XY
W=6 ./ev_lp.sh ens e_ya60n_ks6 "-DLVP=1 -DLVP_HDR=lvp_ya60n.h -DLVP_KS=6" $XY
W=6 ./ev_lp.sh ens e_ya2_ctr "-DLVP=1 -DLVP_HDR=lvp_ya2_60n.h -DLVP_CTR=1 -DLVP_AXES=0" $D $XY
echo Q5DONE
