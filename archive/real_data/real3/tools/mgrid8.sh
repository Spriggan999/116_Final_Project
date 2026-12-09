# v8 motion grid (IMU + GT only, no rendering): bash mgrid8.sh NAME "TIERVALS" WIND "EXTRA" "V8 env (k=v ...)"
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python; mkdir -p /var/tmp/realism-94445/real3/mgrid8; cd /var/tmp/realism-94445/real3/mgrid8
for sc in warehouse8-801-000 forest8-802-000; do [ -n "$(ls $1/$sc* 2>/dev/null)" ] && continue
  env $5 IG_INST=4 IG_WIND=$3 IG_YAW=v8 IG_TIERVALS="$2" IG_EXTRA="$4" timeout 1500 $PY ../tools/imugen8.py $1 g 2.5 5 4 /var/tmp/realism-94445/scenes8/$sc.glb > $1.log 2>&1; done
$PY ../tools/gtmotion.py /var/tmp/realism-94445/real3/mgrid8/$1
