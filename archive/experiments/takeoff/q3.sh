cd /var/tmp/realism-94445/takeoff
until grep -q Q2DONE logs/cand_done.txt; do sleep 20; done
./cand.sh ea_g5f4 "-DEA_ON=1 -DEA_G=0.5 -DEA_FAR=4"
./cand.sh ea_g10f4 "-DEA_ON=1 -DEA_G=1.0 -DEA_FAR=4"
echo Q3DONE >> logs/cand_done.txt
