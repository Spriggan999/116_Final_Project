#!/usr/bin/env bash
# fit_cap.sh TAG "MEMBER FLAGS" [CAP ...] : PIPE_CAP for a kernel member (build_k.sh family k) whose planned scheduler cycles match
#   the same member with the lf cost model at PIPE_CAP 1.55e6 (no kernels), i.e. the kernels' saving goes into the worst frame and
#   the member's cycle lengths (staleness) stay the same. Mean planned cycle length (VINS_PLOG) over the 15 fit feeds
#   (default list below), linear interpolation between the bracketing caps (default caps 1.20e6 1.235e6 1.265e6 1.30e6).
#   Host binaries host_vreal_fc_TAG_*; ~1 min with 6 parallel runs.
#   Fitted (2026-12-03): plain / SIG_PX / DPF_Z0 members 1.265e6, MAX_FEATS 40 1.275e6, WIN 13 1.235e6.
set -e
cd "$(dirname "$0")"
tag=$1; mem=$2; shift 2
caps=("$@"); [ ${#caps[@]} -eq 0 ] && caps=(1.20e6 1.235e6 1.265e6 1.30e6)
FEEDS=${FEEDS:-/var/tmp/realism-94445/fuelwork/r2/fitfeeds.txt}
LF="-DPIPE_EFIX=1 -DPIPE_VALVE=1 -DPIPE_BAL=1 -DPIPE_FXM=1 -DCU_PH0=-77747 -DCU_MID=-5270 -DCU_PHL=5816 -DCU_TRACK=3942 -DCU_CELL=906 -DCU_CFULL=10462 -DCU_SEARCH=145298 -DCU_LK=962 -DCU_LKE=2493 -DCU_TRI=476 -DCU_MSCAN=214 -DCU_F0=5663 -DCU_FM=494 -DCU_FE=1662 -DCU_FE_ON"
T0="-DPIPE_T0=60 -DPIPE_K0=0.9"
KERN="-DSKYLINE=1 -DSKY_ORDER=2 -DSKY_FAST=1 -DSKY_COST=1 -DCU_SKYB=6.2 -DCU_SOLVE=6.23 -DCU_SOLC=17980 -DIMU_FAST=1 -DCU_IMU=20500 -DSCATTER_DIAG=1 -DFEAT_TRI=1"
B=/tmp/learned-$(id -u)/bin
./build_host.sh fc_${tag}_ref $LF $T0 $mem -DPIPE_CAP=1.55e6 2>/dev/null
for c in "${caps[@]}"; do ./build_host.sh fc_${tag}_$c $LF $T0 $KERN $mem -DPIPE_CAP=$c 2>/dev/null; done
T=$(mktemp -d)
cyc() { mkdir -p $T/$1; for fd in $(cat $FEEDS); do echo $fd; done |   # one file per feed (parallel output would interleave)
        xargs -P ${J:-6} -I{} sh -c "VINS_PLOG=1 $B/host_vreal_$1 {} 2>&1 >/dev/null | grep '^PL ' > $T/$1/\$(basename {}).pl"
        cat $T/$1/*.pl | awk '{n++; s+=$3} END{printf "%.4f", s/n}'; }
ref=$(cyc fc_${tag}_ref); echo "ref (lf, cap 1.55e6): mean cycle $ref"
prev=""; for c in "${caps[@]}"; do v=$(cyc fc_${tag}_$c); echo "k cap $c: mean cycle $v"; echo "$c $v" >> /tmp/fc_$$.txt; done
python3 - "$ref" /tmp/fc_$$.txt <<'EOF'
import sys
ref = float(sys.argv[1]); pts = sorted((float(c), float(v)) for c, v in (l.split() for l in open(sys.argv[2])))
best = None
for (c0, v0), (c1, v1) in zip(pts, pts[1:]):
    if (v0 - ref) * (v1 - ref) <= 0 and v0 != v1: best = c0 + (ref - v0) * (c1 - c0) / (v1 - v0)
print('fitted PIPE_CAP:', f'{best:.4g}' if best else 'not bracketed: extend the cap list')
EOF
rm -rf /tmp/fc_$$.txt $T
