cd /var/tmp/realism-94445/learnprior; PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
run() { local o=$1 t=$2 g=$3; for try in 1 2 3 4; do IG_INST=8 $PY imugen.py data/$o $t 2.5 56 8 $PWD/$g > logs/sp1.txt 2>&1; grep -q DONE logs/sp1.txt && { echo "$o $t $g ok"; break; }; tail -2 logs/sp1.txt; sleep 15; done; }
run sp3 x3fast scenes/sp/warehouse-3900-000.glb
run sp3 x3fast scenes/sp/forest-3901-000.glb
IG_EXTRA="CONNECTION_DISTANCE=12.0" run sp4 xfast scenes/sp/warehouse-3900-000.glb
IG_EXTRA="CONNECTION_DISTANCE=12.0" run sp4 xfast scenes/sp/forest-3901-000.glb
IG_EXTRA="CONNECTION_DISTANCE=12.0;ROADMAP_SPACING=3.0" run sp5 x3fast scenes/sp/warehouse-3900-000.glb
IG_EXTRA="CONNECTION_DISTANCE=12.0;ROADMAP_SPACING=3.0" run sp5 x3fast scenes/sp/forest-3901-000.glb
echo SPDONE
