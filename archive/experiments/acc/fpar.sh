#!/usr/bin/env bash
# fpar.sh WASM : fast fuel over s3 + s4 + s3real + feedchk + euroc feeds in 6 parallel chunks -> fp/<tag>.<i>.txt ; summary
W=$1; tag=$(basename $W .wasm); PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
ls -d /tmp/learned-94445/feeds/s3-*/* /tmp/learned-94445/feeds/s4-*/* /var/tmp/realism-94445/s3real/feeds/*/* /var/tmp/lf-94445/feedchk/* /tmp/learned-94445/feeds/euroc-mh/* 2>/dev/null | grep -v '\.tmp' > fp/$tag.list
split -n l/6 -d fp/$tag.list fp/$tag.chunk.
for c in fp/$tag.chunk.*; do i=${c##*.}; $PY /var/tmp/lf-94445/fuelprof.py $W $(cat $c) > fp/$tag.$i.txt 2>&1 & done; wait
grep -h "^ALL" fp/$tag.[0-9]*.txt; grep -hv "^ALL" fp/$tag.[0-9]*.txt | grep " max " | sort -t'x' -k2 | awk '{gsub(",","",$3); if ($3>m) {m=$3; l=$0}} END {print "WORST", l}'
