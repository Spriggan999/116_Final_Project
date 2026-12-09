#!/usr/bin/env bash
# fz.sh NAME "FLAGS" [SRC] : wasm + sandbox fuel (4 eps) + 2-phase dev eval -> fuel.txt
G=/var/tmp/realism-94445/goats; cd $G; n=$1; x=$2; src=${3:-solution.cpp}
./bw.sh $n $src $x > logs/bw_$n.txt 2>&1 || { echo "$n WASM FAIL" >> fuel.txt; exit 1; }
./sb.sh $n; F=$(grep MEAN logs/sb_$n.txt)
L=$(./sw.sh $n $src "$x" | cut -c1-120)
echo "$n | $F | $L | $x" >> fuel.txt; echo "$n | $F | $L"
