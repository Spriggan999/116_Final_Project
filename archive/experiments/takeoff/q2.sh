cd /var/tmp/realism-94445/takeoff
./cand.sh ea_g5 "-DEA_ON=1 -DEA_G=0.5"
./cand.sh ea_g5p2 "-DEA_ON=1 -DEA_G=0.5 -DEA_PAR=0.02 -DEA_N=6"
./cand.sh ea_q65 "-DEA_ON=1 -DEA_Q=0.65"
./cand.sh ea_far4 "-DEA_ON=1 -DEA_FAR=4"
echo Q2DONE >> logs/cand_done.txt
