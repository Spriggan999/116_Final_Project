#!/usr/bin/env bash
# build_k.sh host|wasm NAME [--family k|c|lf|x155] "FLAGS member 0" "FLAGS member 1" ...
#   Ensemble of vins_fast members with the fast linear-algebra kernels (vins_hi_e5_k.wasm = the five vins_hi_e5 members, family k).
#   Each member = x155 pipeline flags (make_ens.py) + family flags + the member's own flags. A member's flags are given WITHOUT the
#   pipeline/cost-model settings (e.g. "-DDPF_SIG=2.0 ... -DWIN=13"); any member (vins_hi list, BO-tuned vins_hibo members, ...) works.
#   family k    (default): lf cost model (LF) + start-up cap (T0) + kernels (KERN) + per-member PIPE_CAP (see cap_for below)
#          c    : cap-only control: LF + T0 + the same per-member PIPE_CAP, no kernels
#          lf   : LF + T0, PIPE_CAP 1.55e6 (= vins_router_flf members)
#          x155 : nothing added (= vins_hi_e5 members when given vins_hi's member flags)
#   PIPE_CAP per member (k, c): if the member names -DPIPE_CAP it is kept; else chosen from WIN / MAX_FEATS so that the planned
#   scheduler cycles match the lf member at 1.55e6 (fit_cap.sh; 15 fit feeds): default 1.265e6, MAX_FEATS 40 -> 1.275e6,
#   WIN 13 -> 1.235e6. Other WIN / MAX_FEATS values: run fit_cap.sh first and pass -DPIPE_CAP explicitly.
#   host -> /tmp/learned-<uid>/bin/host_vreal_NAME ; wasm -> ./NAME.wasm
set -e
cd "$(dirname "$0")"
kind=$1; name=$2; shift 2
fam=k; if [ "$1" = --family ]; then fam=$2; shift 2; fi
LF="-DPIPE_EFIX=1 -DPIPE_VALVE=1 -DPIPE_BAL=1 -DPIPE_FXM=1 -DCU_PH0=-77747 -DCU_MID=-5270 -DCU_PHL=5816 -DCU_TRACK=3942 -DCU_CELL=906 -DCU_CFULL=10462 -DCU_SEARCH=145298 -DCU_LK=962 -DCU_LKE=2493 -DCU_TRI=476 -DCU_MSCAN=214 -DCU_F0=5663 -DCU_FM=494 -DCU_FE=1662 -DCU_FE_ON"
T0="-DPIPE_T0=60 -DPIPE_K0=0.9"
KERN="-DSKYLINE=1 -DSKY_ORDER=2 -DSKY_FAST=1 -DSKY_COST=1 -DCU_SKYB=6.2 -DCU_SOLVE=6.23 -DCU_SOLC=17980 -DIMU_FAST=1 -DCU_IMU=20500 -DSCATTER_DIAG=1 -DFEAT_TRI=1"
cap_for() {   # member flags -> PIPE_CAP flag
  local m="$1" w f
  [[ "$m" =~ -DPIPE_CAP= ]] && { echo ""; return; }
  w=$(echo "$m" | grep -o -- '-DWIN=[0-9]*' | tail -1 | cut -d= -f2); f=$(echo "$m" | grep -o -- '-DMAX_FEATS=[0-9]*' | tail -1 | cut -d= -f2)
  if [ -n "$w" ] && [ "$w" != 11 ]; then
    [ "$w" = 13 ] && [ -z "$f" ] && { echo "-DPIPE_CAP=1.235e6"; return; }
    echo "build_k.sh: no fitted cap for WIN=$w MAX_FEATS=$f (run fit_cap.sh, pass -DPIPE_CAP)" >&2; exit 1
  fi
  if [ -n "$f" ] && [ "$f" != 32 ]; then
    [ "$f" = 40 ] && { echo "-DPIPE_CAP=1.275e6"; return; }
    echo "build_k.sh: no fitted cap for MAX_FEATS=$f (run fit_cap.sh, pass -DPIPE_CAP)" >&2; exit 1
  fi
  echo "-DPIPE_CAP=1.265e6"
}
args=()
for m in "$@"; do
  case $fam in
    k)    c=$(cap_for "$m"); args+=("$LF $T0 $KERN $c $m") ;;
    c)    c=$(cap_for "$m"); args+=("$LF $T0 $c $m") ;;
    lf)   args+=("$LF $T0 $m") ;;
    x155) args+=("$m") ;;
    *) echo "unknown family $fam"; exit 1 ;;
  esac
done
for a in "${args[@]}"; do echo "member: $a"; done
./build_ens.sh $kind $name "${args[@]}"
