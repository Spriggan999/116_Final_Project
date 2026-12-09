#!/bin/bash
# encdata 2026-12-05 03:00: more TartanAir v2 (after ta_resume.sh and ta_hard.sh; one converter at a time, <= 6 requests/s).
# New TRAIN environments (large outdoor / industrial depth, dark, low texture) + Data_hard of more environments.
# Envs without TartanGround labels (TerrainBlending, ShoreCaves) have sem unavailable (depth/pose/flow only).
set -u -o pipefail
E=/var/tmp/realism-94445/enc
cd "$E"; export PYTHONPATH="${PYTHONPATH:-}"; source tools/env.sh
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
while pgrep -f "bash tools/ta_(resume|hard)[.]sh" > /dev/null; do sleep 60; done
one() {
  local env=$1 src=$2 dom=$3 single=$4 wide=$5 diff=$6 id=ta-$1; [ "$6" = easy ] || id=ta-$1-$6
  [ -f "data/queue/done/$id" ] && return 0
  while [ "$(df --output=avail -B1 / | tail -1)" -lt 9663676416 ]; do echo "PAUSED low disk $id"; sleep 120; done
  "$PY" tools/conv_ta.py "$env" --diff "$diff" --source "$src" --domain "$dom" --out "data/shards/main/$src" --single "$single" --wide "$wide" --seed 3 --rps 6 --threads 6
  local rc=$?
  [ "$rc" -eq 0 ] && touch "data/queue/done/$id"
  return "$rc"
}
one NordicHarbor ta_wh warehouse 120 40 easy
one TerrainBlending ta_fo forest 120 40 easy
one SeasonalForestWinterNight ta_fo forest 120 40 easy
one EndofTheWorld ta_wh warehouse 120 40 easy
one ShoreCaves ta_fo forest 120 40 easy
one DesertGasStation ta_wh warehouse 100 30 easy
one Sewerage ta_wh warehouse 80 30 hard
one SeasonalForestWinter ta_fo forest 80 30 hard
one OldIndustrialCity ta_wh warehouse 80 30 hard
one CarWelding ta_wh warehouse 80 30 hard
one House ta_room room 80 30 hard
one Office ta_room room 80 30 hard
one Restaurant ta_rm room 80 30 hard
one UrbanConstruction ta_wh warehouse 80 30 hard
one WaterMillNight ta_fo forest 80 30 hard
echo "TA EXTRA ALL DONE $(date +%T)"
