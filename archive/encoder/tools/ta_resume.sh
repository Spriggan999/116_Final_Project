#!/bin/bash
set -u -o pipefail
E=/var/tmp/realism-94445/enc
cd "$E"; export PYTHONPATH="${PYTHONPATH:-}"; source tools/env.sh
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
one() {
  local env=$1 src=$2 dom=$3 single=$4 wide=$5 id=ta-$1
  [ -f "data/queue/done/$id" ] && return 0
  while [ "$(df --output=avail -B1 / | tail -1)" -lt 09663676416 ]; do echo "PAUSED low disk $id"; sleep 60; done
  # Deterministic regeneration replaces atomic shard files; no deletion of completed shards.
  "$PY" tools/conv_ta.py "$env" --source "$src" --domain "$dom" --out "data/shards/main/$src" --single "$single" --wide "$wide" --seed 1 --rps 6 --threads 6
  local rc=$?
  [ "$rc" -eq 0 ] && touch "data/queue/done/$id"
  return "$rc"
}
one Supermarket ta_wh warehouse 260 40
one ForestEnv ta_fo forest 220 35
one House ta_room room 110 20
one CarWelding ta_wh warehouse 260 40
one SeasonalForestAutumn ta_fo forest 180 30
one AbandonedFactory2 ta_wh warehouse 140 20
one SeasonalForestSpring ta_fo forest 130 20
one Office ta_room room 110 20
one Gascola ta_fo forest 180 30
one SeasonalForestWinter ta_fo forest 180 30
one AbandonedFactory ta_wh warehouse 140 20
# held-out public sources (whole environments, never trained on)
one IndustrialHangar ta_wh_ho warehouse 140 20
one GreatMarsh ta_fo_ho forest 140 20
# training diversity (2026-12-05): teacher val/held-out gap is data-diversity limited
one FactoryWeather ta_wh warehouse 140 20
one Hospital ta_rm room 140 20
one Restaurant ta_rm room 140 20
# 01:35 large-depth outdoor / industrial for metric-depth scale (coordinator: depth worst in large outdoor + warehouse)
one ConstructionSite ta_wh warehouse 140 30
one CoalMine ta_wh warehouse 140 30
one WaterMillDay ta_fo forest 140 30
# 02:45 user: diversity where encoders fail (large outdoor/industrial depth, forests, dark/low texture), all TRAIN sources
one Sewerage ta_wh warehouse 140 30
one SeasonalForestSummerNight ta_fo forest 140 30
one OldIndustrialCity ta_wh warehouse 140 30
one OldScandinavia ta_fo forest 140 30
one AbandonedCable ta_wh warehouse 140 30
one WaterMillNight ta_fo forest 140 30
one UrbanConstruction ta_wh warehouse 140 30
one AbandonedSchool ta_rm room 140 30
one Slaughter ta_wh warehouse 140 30
one Ruins ta_fo forest 140 30
one Prison ta_rm room 140 30
echo "TA RESUME ALL DONE $(date +%T)"
