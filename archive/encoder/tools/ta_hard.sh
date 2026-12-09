#!/bin/bash
# encdata 2026-12-05: TartanAir v2 Data_HARD trajectories (aggressive 6-DoF motion: agile/fast-rotation diversity) of
# environments already in the index, each into the SAME source as its easy data (held-out envs stay held-out).
# Completion marker data/queue/done/ta-<ENV>-hard; build_index/make_splits treat (env, diff) separately (val = last hard trajectory).
# Waits until tools/ta_resume.sh is not running (one TartanAir converter at a time, <= 6 requests/s).
set -u -o pipefail
E=/var/tmp/realism-94445/enc
cd "$E"; export PYTHONPATH="${PYTHONPATH:-}"; source tools/env.sh
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
while pgrep -f "bash tools/ta_resume[.]sh" > /dev/null; do sleep 60; done
one() {
  local env=$1 src=$2 dom=$3 single=$4 wide=$5 id=ta-$1-hard
  [ -f "data/queue/done/$id" ] && return 0
  while [ "$(df --output=avail -B1 / | tail -1)" -lt 9663676416 ]; do echo "PAUSED low disk $id"; sleep 120; done
  "$PY" tools/conv_ta.py "$env" --diff hard --source "$src" --domain "$dom" --out "data/shards/main/$src" --single "$single" --wide "$wide" --seed 2 --rps 6 --threads 6
  local rc=$?
  [ "$rc" -eq 0 ] && touch "data/queue/done/$id"
  return "$rc"
}
one IndustrialHangar ta_wh_ho warehouse 80 30
one GreatMarsh ta_fo_ho forest 80 30
one ForestEnv ta_fo forest 80 30
one AbandonedFactory ta_wh warehouse 80 30
one Gascola ta_fo forest 80 30
one ConstructionSite ta_wh warehouse 80 30
one SeasonalForestAutumn ta_fo forest 80 30
one Supermarket ta_wh warehouse 80 30
one WaterMillDay ta_fo forest 80 30
one CoalMine ta_wh warehouse 80 30
one Hospital ta_rm room 80 30
one OldScandinavia ta_fo forest 80 30
one FactoryWeather ta_wh warehouse 80 30
echo "TA HARD ALL DONE $(date +%T)"
