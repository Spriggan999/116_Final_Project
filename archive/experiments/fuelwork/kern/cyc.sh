#!/bin/bash
# cyc.sh HOSTBIN : mean planned cycle length over fit feeds (VINS_PLOG)
for fd in $(cat /var/tmp/realism-94445/fuelwork/r2/fitfeeds.txt); do VINS_PLOG=1 $1 $fd 2>&1 >/dev/null | grep "^PL "; done | awk '{n++; s+=$3; if($3>=3)c3++} END{printf "cycles %d mean len %.3f frac>=3 %.3f\n", n, s/n, c3/n}'
