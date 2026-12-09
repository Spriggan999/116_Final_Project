#!/usr/bin/env bash
cd /var/tmp/realism-94445/learnprior
D="s3-dev s3-warehouse-dev s3-forest-dev agile-hard-dev agile-xfast-dev normal-dev yaw-dev"
W=6 ./ev_lp.sh ens e_ya60n "-DLVP=1 -DLVP_HDR=lvp_ya60n.h" $D
W=6 ./ev_lp.sh ens e_ya120n "-DLVP=1 -DLVP_HDR=lvp_ya120n.h" $D
echo Q2DONE
