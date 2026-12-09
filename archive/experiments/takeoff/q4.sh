cd /var/tmp/realism-94445/takeoff
until grep -q Q3DONE logs/cand_done.txt; do sleep 20; done
./cand.sh ea_g5q65 "-DEA_ON=1 -DEA_G=0.5 -DEA_Q=0.65"
echo Q4DONE >> logs/cand_done.txt
