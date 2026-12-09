# motion grid (IMU only): bash mgrid.sh NAME "TIERVALS" WIND "EXTRA" YAW
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python; cd /var/tmp/realism-94445/real3/mgrid
for sc in warehouse7-701-000 forest7-702-000; do [ -n "$(ls $1/$sc* 2>/dev/null)" ] && continue
  IG_INST=4 IG_WIND=$3 IG_YAW="${5:-3.14159,0}" IG_TIERVALS="$2" IG_EXTRA="$4" timeout 900 $PY ../tools/imugen7.py $1 g 2.5 5 4 /var/tmp/realism-94445/scenes7/$sc.glb > /dev/null 2>&1; done
$PY ../tools/motionstats.py $1
