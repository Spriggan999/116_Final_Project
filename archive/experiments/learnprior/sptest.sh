cd /var/tmp/realism-94445/learnprior; PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
for g in scenes/sp/*.glb; do for t in hard xfast xxfast; do for try in 1 2 3 4; do IG_INST=8 $PY imugen.py data/sp $t 2.5 55 8 $PWD/$g > logs/sp1.txt 2>&1; grep -E "round" logs/sp1.txt; grep -q DONE logs/sp1.txt && break; sleep 15; done; done; done; echo SPDONE
