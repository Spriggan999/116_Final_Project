#!/usr/bin/env bash
# held-out s4 replication: sim-side ensembles vs G1's sim side (sf_dk_mf16), VR_SKIP 0/7/13/30
R=/tmp/claude-94445/s/485853223636/scratchpad/rep/rep.sh
for b in sf_dk_mf16 sf_sh24 sf_sh32 sf_sh3 sf_sh4; do for s in s4-forest s4-warehouse; do for f in /tmp/learned-94445/feeds/$s/*; do for k in 0 7 13 30; do echo "$b $f $k"; done; done; done; done | xargs -P 3 -n 3 bash $R
echo S4 DONE
