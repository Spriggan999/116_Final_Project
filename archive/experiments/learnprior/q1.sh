D="s3-dev s3-warehouse-dev s3-forest-dev agile-hard-dev agile-xfast-dev normal-dev"
W=4 ./ev_lp.sh one p60_all "-DLVP=1" $D
W=4 ./ev_lp.sh one p60_lat "-DLVP=1 -DLVP_AXES=2" $D
W=4 ./ev_lp.sh one p60_k0 "-DLVP=1 -DLVP_KEEP=0" $D
W=4 ./ev_lp.sh one p60_ks2 "-DLVP=1 -DLVP_KS=2" $D
echo Q1DONE
