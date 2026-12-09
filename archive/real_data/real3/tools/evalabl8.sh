#!/usr/bin/env bash
# evaluate an ablation set then free its frames: bash evalabl8.sh SET
R=/var/tmp/realism-94445/real3; PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python; T=$R/tools
OS=/tmp/learned-94445/bin/host_vhix_vfy_os; DUP=/tmp/learned-94445/bin/host_vreal_vfy_dup; s=$1
ln -sfn $R/feeds/$s /tmp/learned-94445/feeds/r3-$s
$PY $T/realstats.py run $R/feeds/$s --workers 8 > /dev/null 2>&1
$PY /var/tmp/realism-94445/real2/tools/evalreal.py $OS --sets r3-$s --workers 10
$PY /var/tmp/realism-94445/vreal/py/pe.py run $DUP '' r3-$s --w 10 | head -1
$PY $T/prefix7.py 60 r3-$s
$PY $T/diag7.py r3-$s
$PY $T/gtmotion.py r3-$s
rm -f $R/feeds/$s/*/frames.g8; echo "EVALABL $s DONE (frames freed) $(date +%T)"
