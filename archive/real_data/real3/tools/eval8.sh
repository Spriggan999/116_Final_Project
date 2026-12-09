#!/usr/bin/env bash
# v8 evaluation of one split: bash eval8.sh dev|test   (clean set first, then sensor layer with clean frames freed)
R=/var/tmp/realism-94445/real3; PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python; T=$R/tools
OS=/tmp/learned-94445/bin/host_vhix_vfy_os; DUP=/tmp/learned-94445/bin/host_vreal_vfy_dup; sp=$1
ln -sfn $R/feeds/v8c-$sp /tmp/learned-94445/feeds/r3-v8c-$sp
echo "== $(date +%T) clean v8c-$sp: stats, os101, dup"
$PY $T/realstats.py run $R/feeds/v8c-$sp --workers 8 > /dev/null 2>&1
$PY /var/tmp/realism-94445/real2/tools/evalreal.py $OS --sets r3-v8c-$sp --workers 10
$PY /var/tmp/realism-94445/vreal/py/pe.py run $DUP '' r3-v8c-$sp --w 10 | head -1
$PY $T/prefix7.py 60 r3-v8c-$sp
echo "== $(date +%T) sensor layer -> v8-$sp (clean frames freed)"
bash $T/apply8.sh v8c-$sp v8-$sp
$PY $T/realstats.py run $R/feeds/v8-$sp --workers 8 > /dev/null 2>&1
$PY /var/tmp/realism-94445/real2/tools/evalreal.py $OS --sets r3-v8-$sp --workers 10
$PY /var/tmp/realism-94445/vreal/py/pe.py run $DUP '' r3-v8-$sp --w 10 | head -1
$PY $T/prefix7.py 60 r3-v8-$sp
echo "== paired"
$PY $T/paired.py $OS r3-v8c-$sp $OS r3-v8-$sp
for s in r3-v8c-$sp r3-v8-$sp; do $PY $T/paired.py $OS $s $DUP $s; done
$PY $T/diag7.py r3-v8c-$sp r3-v8-$sp
$PY $T/gtmotion.py r3-v8c-$sp
echo "EVAL8 $sp DONE $(date +%T)"
