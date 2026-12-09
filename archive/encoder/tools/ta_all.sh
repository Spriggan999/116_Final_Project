#!/usr/bin/env bash
# TartanAir v2 conversion queue (CPU + network only, no GPU). One environment per call, <= 8 range requests per second in total.
cd /var/tmp/realism-94445/enc; source tools/env.sh; mkdir -p data/queue/done
one() { local env=$1 src=$2 dom=$3 single=$4 wide=$5; local id=ta-$env
  [ -f data/queue/done/$id ] && return
  rm -f data/shards/main/$src/$src-$env-easy-*.zip data/shards/main/$src/$src-$env-easy-*.tmp
  $PY tools/conv_ta.py $env --source $src --domain $dom --out data/shards/main/$src --single $single --wide $wide --seed 1 2>&1 | grep -v Warning \
    && grep -q "\[$env\] DONE" logs/ta_all.log && touch data/queue/done/$id; }
one Supermarket          ta_wh   warehouse 260 40
one ForestEnv            ta_fo   forest    220 35
one House                ta_room room      110 20
one CarWelding           ta_wh   warehouse 260 40
one SeasonalForestAutumn ta_fo   forest    180 30
one AbandonedFactory2    ta_wh   warehouse 140 20
one SeasonalForestSpring ta_fo   forest    130 20
one Office               ta_room room      110 20
one Gascola              ta_fo   forest    180 30
one SeasonalForestWinter ta_fo   forest    180 30
one AbandonedFactory     ta_wh   warehouse 140 20
echo "TA ALL DONE $(date +%T)"
