#!/usr/bin/env bash
cd /var/tmp/realism-94445/learnprior; until grep -q Q2DONE logs/q2.log; do sleep 20; done
D="s3-dev s3-warehouse-dev s3-forest-dev agile-hard-dev agile-xfast-dev normal-dev yaw-dev"
W=6 ./ev_lp.sh ens e_ya60n_ks3 "-DLVP=1 -DLVP_HDR=lvp_ya60n.h -DLVP_KS=3" $D
W=6 ./ev_lp.sh ens e_ya60n_ks6 "-DLVP=1 -DLVP_HDR=lvp_ya60n.h -DLVP_KS=6" $D
W=6 ./ev_lp.sh ens e_ya60n_ks3g "-DLVP=1 -DLVP_HDR=lvp_ya60n.h -DLVP_KS=3 -DLVP_GATE=1.5" $D
echo Q3DONE
