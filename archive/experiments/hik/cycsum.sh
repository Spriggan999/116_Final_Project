#!/bin/bash
# cycsum.sh NAME... : mean planned cycle length (all fit feeds)
for n in "$@"; do printf "%-22s " $n; cat /var/tmp/realism-94445/hik/plog/$n/*.pl | awk '{n++; s+=$3; if($3>=3)c3++} END{printf "files ok, cycles %d mean len %.3f frac>=3 %.3f\n", n, s/n, c3/n}'; ls /var/tmp/realism-94445/hik/plog/$n/*.pl | wc -l; done
