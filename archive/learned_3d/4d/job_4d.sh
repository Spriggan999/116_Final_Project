#!/bin/bash
# resumable 4DAnything runs (canonical-frame mesh via SAM 3D mesh decoder) + Gaussian recolour
P=/var/tmp/realism-94445/4d/venv/bin/python; S=/var/tmp/novel-approaches-94445/private; O=/var/tmp/realism-94445/4d/out; F=/var/tmp/realism-94445/4d/frames
cd $S
for n in pj2 pj8 pj16; do
  [ -f $O/${n}_4d.npz ] || $P -W ignore fourd_obj.py $O/${n}_4d.npz --frames $F/$n --max-frames 32 --4d 2>&1 | grep -v INFO | grep "FOURD\|Error\|overlaid\|warm-start\|\[ss\]" | cut -c1-400
done
[ -f $O/pj2_4d_gs.npz ] || $P -W ignore sam3d_gscolor.py $O/pj2_4d.npz $O/pj2_4d_gs.npz 2>&1 | grep GSCOLOR | cut -c1-200
echo JOBDONE
