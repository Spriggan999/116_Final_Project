#!/usr/bin/env bash
# CPU side files (integer network, 30x40 grid) for the downstream sets.  bash student/side_cpu.sh NAME [CKPT]
E=/var/tmp/realism-94445/enc; cd $E; export PYTHONPATH="${PYTHONPATH:-}"; source tools/env.sh; export PYTHONPATH=$E/pydeps:$E:$PYTHONPATH
n=$1; ck=${2:-ckpt/$n/last.pt}
for s in real2-dev yaw-dev r3-v7f-dev r3-v8f-dev; do
  [ -f student/side/$n/$s/.done ] && continue
  SIDE_BS=128 nice $PY student/export_side.py --ckpt $ck --out student/side/$n --sets $s --grid 30x40 --device cpu --threads 8 >> student/logs/side-$n.log 2>&1 && touch student/side/$n/$s/.done
done
echo "SIDE DONE $n $(date)" >> student/logs/side-$n.log
