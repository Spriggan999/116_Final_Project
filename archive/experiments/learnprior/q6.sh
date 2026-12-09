#!/usr/bin/env bash
cd /var/tmp/realism-94445/learnprior
T="s3-test s3-warehouse-test s3-forest-test s4-warehouse s4-forest agile-hard-test agile-xfast-test fresh-hard fresh-xfast heldout test2-hard test2-xfast yaw-test"
cp res/e_ya60n_ctr.txt res/e_ya60n_ctr_XY.txt
W=6 ./ev_lp.sh ens e_ya60n_ctr "-DLVP=1 -DLVP_HDR=lvp_ya60n.h -DLVP_CTR=1 -DLVP_AXES=0" $T
cp res/e_ya60n_ctr.txt res/e_ya60n_ctr_TEST.txt
B=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches
S3="-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2"; O="-DOUT_SCALE=1.01"; X="-DLVP=1 -DLVP_HDR=lvp_ya60n.h -DLVP_CTR=1 -DLVP_AXES=0"
cd $B/vins_lp && ./build_k.sh wasm vins_lp_ctr60 "$S3 $O $X" "$S3 -DMAX_FEATS=40 $O $X" "$S3 -DSIG_PX=0.8 $O $X" "$S3 -DWIN=13 $O $X" "$S3 -DDPF_Z0=2.6 $O $X" 2>&1 | tail -2
mkdir -p /var/tmp/realism-94445/learnprior/fuel
/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python $B/msckf/sandbox_eval.py $B/vins_lp/vins_lp_ctr60.wasm /var/tmp/realism-94445/fuelzips/zips/*.zip --workers 3 --out /var/tmp/realism-94445/learnprior/fuel/ctr60 2>&1 | tail -15
echo Q6DONE
