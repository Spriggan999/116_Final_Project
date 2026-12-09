#!/usr/bin/env bash
# Fly the simulator through one scene (2 flights, realistic camera) and write an mp4 per flight.
#   bash make_video.sh SCENE.glb NAME
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
P=/var/tmp/novel-approaches-94445/private; R=/var/tmp/realism-94445
g=$1; name=$2
export GEN_OUT_ROOT=$R/video/eps GEN_SPOOL=$R/video/spool_$name GEN_CAMERA=real
mkdir -p $GEN_SPOOL
ls $R/video/eps/$name/*.zip >/dev/null 2>&1 || timeout -k 10 1800 $PY $P/gen_stage3_glb.py $name hard 2.5 4242 2 $g 2>&1 | grep -E "steps \(|rror"
\rm -rf $GEN_SPOOL
for z in $R/video/eps/$name/*.zip; do
  $PY - "$z" "$R/video/$(basename $z .zip).mp4" <<'PYEOF'
import sys, zipfile, numpy as np, cv2
z = zipfile.ZipFile(sys.argv[1]); names = sorted((n for n in z.namelist() if n.endswith('.png')), key=lambda n: int(n.rsplit('/', 1)[1][:-4]))
vw = None
for n in names:
    im = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
    if vw is None:
        vw = cv2.VideoWriter(sys.argv[2], cv2.VideoWriter_fourcc(*'mp4v'), 20, (im.shape[1], im.shape[0]))
    vw.write(im)
vw.release(); print('wrote', sys.argv[2], len(names), 'frames')
PYEOF
done
echo "=== VIDEO DONE $(date)"
