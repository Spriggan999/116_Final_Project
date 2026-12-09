#!/usr/bin/env bash
# mixheld.sh BITS... : host sim-side ensembles of the mixes, held-out runs vs sf_dk_mf16 (s4 VR_SKIP 0/7/13/30, train-hard/med 0/13)
cd /var/tmp/realism-94445/proxy; source tools/mixflags.sh
for b in "$@"; do IFS='|' read -ra M <<< "$(mixflags $b)"; bash tools/bens.sh host mix$b 6.0f "${M[@]}" & done; wait
R=/tmp/claude-94445/s/485853223636/scratchpad/rep/rep.sh
for bin in sf_dk_mf16 $EXTRA $(for b in "$@"; do echo sf_mix$b; done); do
  for s in s4-forest s4-warehouse; do for f in /tmp/learned-94445/feeds/$s/*; do for k in 0 7 13 30; do echo "$bin $f $k"; done; done; done
  for s in train-hard train-med; do for f in /tmp/learned-94445/feeds/$s/*; do for k in 0 13; do echo "$bin $f $k"; done; done; done
done | xargs -P ${HP:-6} -n 3 bash $R > logs/mixheld.txt
echo HELD DONE >> logs/mixheld.txt
