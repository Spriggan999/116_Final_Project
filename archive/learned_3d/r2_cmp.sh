#!/bin/bash
# side-by-side asset comparison through our renderer: bash r2_cmp.sh OUT.png DIST LOOKZ CAMZ ASSET.glb...
# row 1: from the front (-y), row 2: from 45 deg left-behind, row 3: from above-right. 640x480 tiles, n assets per row.
S=/var/tmp/novel-approaches-94445/private; PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
out=$1; d=$2; lz=$3; cz=$4; shift 4
T=/var/tmp/realism-94445/4d/r2/show; mkdir -p $T
g=4.0; $PY $S/showcase.py $T/cmp.glb "$@" --gap $g > /dev/null
cams=""; n=$#
for i in $(seq 0 $((n-1))); do x=$(python3 -c "print($g*($i+0.6))"); cams="$cams;$x,-$d,$cz,$x,0,$lz"; done
for i in $(seq 0 $((n-1))); do x=$(python3 -c "print($g*($i+0.6))"); cams="$cams;$(python3 -c "print($x-$d*0.7)"),$(python3 -c "print($d*0.7)"),$cz,$x,0,$lz"; done
for i in $(seq 0 $((n-1))); do x=$(python3 -c "print($g*($i+0.6))"); cams="$cams;$(python3 -c "print($x+$d*0.6)"),-$(python3 -c "print($d*0.5)"),$(python3 -c "print($cz+$d*0.5)"),$x,0,$lz"; done
bash $S/r2_preview.sh $T/cmp.glb $out --cols $n --cams "${cams:1}" --fov 60 --size 480x480 2>&1 | grep -v Warn | tail -1
