#!/usr/bin/env bash
# dense-label sources ours_s3wh / ours_s3fo. Seeds 1401-1416 -> train (1409-1416 added 06:35), 1451-1452 -> val (per kind). No overlap with eval/test
# seeds (101-108 s3, 121-128 dev2, 196-199, s4 241-244, realism 2xx/7xx, our 9xx). Resumable; 3 at once (CPU only).
source /var/tmp/realism-94445/enc/tools/env.sh
P=/var/tmp/novel-approaches-94445/private; S=$ENC/data/scenes_s3gen
one() { local kind=$1 s=$2; [ -f $S/$kind-$s-000.glb ] && return
  (cd $P && timeout 1200 $PY scenegen.py $S --kind $kind --count 1 --seed $s > $ENC/logs/scene_s3gen-$kind-$s.log 2>&1)
  echo "$(date +%T) $kind-$s $([ -f $S/$kind-$s-000.glb ] && echo ok || echo FAILED)"; }
export -f one; export P S
for s in 1401 1451 1402 1452 1403 1404 1405 1406 1407 1408 1409 1410 1411 1412 1413 1414 1415 1416; do echo "warehouse $s"; echo "forest $s"; done | xargs -P 3 -L 1 bash -c 'one $0 $1'
echo "S3GEN SCENES DONE $(date +%T)"
