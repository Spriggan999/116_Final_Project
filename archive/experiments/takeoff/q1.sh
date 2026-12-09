cd /var/tmp/realism-94445/takeoff
./cand.sh base "" "0 1 2 3"
./cand.sh ea "-DEA_ON=1"
./cand.sh ea_g1 "-DEA_ON=1 -DEA_G=0.1"
./cand.sh ea_far4 "-DEA_ON=1 -DEA_FAR=4"
./cand.sh ea_p05 "-DEA_ON=1 -DEA_PAR=0.05"
./cand.sh ea_t100 "-DEA_ON=1 -DEA_T=100"
./cand.sh ea_q35 "-DEA_ON=1 -DEA_Q=0.35"
echo Q1DONE >> logs/cand_done.txt
