#!/usr/bin/env bash
# New training scenes for the encoder set (fresh seeds 9xx: none of the host dev/test feed scenes 2xx/7xx/8xx are used).
# bash make_scenes.sh  (resumable; 3 generators at once)
source /var/tmp/realism-94445/enc/tools/env.sh
P=/var/tmp/novel-approaches-94445/private; S=$ENC/data/scenes
one() { local gen=$1 name=$2 seed=$3; local f=$S/$name-$seed-000.glb
  [ -f $f ] && return; local t0=$(date +%s)
  (timeout 2400 $PY $ENC/tools/run_gen.py $P/$gen $S --count 1 --seed $seed > $ENC/logs/scene_$name-$seed.log 2>&1)
  echo "$(date +%T) $name-$seed $([ -f $f ] && echo ok || echo FAILED) $(( $(date +%s) - t0 ))s"; }
export -f one; export P S
{
 # interleaved so that every domain has scenes early
 for i in 0 1 2 3 4 5 6 7 8 9 10 11; do
   echo "scenegen8.py warehouse8 $((901+i))"; echo "forest_ig6.py forest8 $((931+i))"
   [ $i -lt 6 ] && { echo "scenegen7.py warehouse7 $((951+i))"; echo "forest_ig5.py forest7 $((961+i))"; }
   [ $i -lt 4 ] && { echo "scenegen6.py warehouse6 $((971+i))"; echo "forest_ig4.py forest6 $((981+i))"; }
 done
} | xargs -P 3 -L 1 bash -c 'one $0 $1 $2'
echo "SCENES DONE $(date +%T)"
