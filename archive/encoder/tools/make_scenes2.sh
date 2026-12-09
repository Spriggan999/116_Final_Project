#!/usr/bin/env bash
# encdata 2026-12-05: MORE training scenes (fresh seeds, all TRAIN by the split rules: ours_wh8 913-918, ours_fo8 943-948,
# ours_wh7 957-959, ours_fo7 967-969). Same generators as make_scenes.sh. Resumable; 2 at once.
source /var/tmp/realism-94445/enc/tools/env.sh
P=/var/tmp/novel-approaches-94445/private; S=$ENC/data/scenes
one() { local gen=$1 name=$2 seed=$3; local f=$S/$name-$seed-000.glb
  [ -f $f ] && return; local t0=$(date +%s)
  (timeout 2400 $PY $ENC/tools/run_gen.py $P/$gen $S --count 1 --seed $seed > $ENC/logs/scene_$name-$seed.log 2>&1)
  echo "$(date +%T) $name-$seed $([ -f $f ] && echo ok || echo FAILED) $(( $(date +%s) - t0 ))s"; }
export -f one; export P S
{
 for i in 0 1 2 3 4 5; do
   echo "scenegen8.py warehouse8 $((913+i))"; echo "forest_ig6.py forest8 $((943+i))"
   [ $i -lt 3 ] && { echo "scenegen7.py warehouse7 $((957+i))"; echo "forest_ig5.py forest7 $((967+i))"; }
 done
} | xargs -P 2 -L 1 bash -c 'one $0 $1 $2'
echo "SCENES2 DONE $(date +%T)"
