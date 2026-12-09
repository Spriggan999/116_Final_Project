#!/bin/bash
# resumable: SAM 3D single image -> mesh npz -> Gaussian recolour
P=/var/tmp/realism-94445/4d/venv/bin/python; S=/var/tmp/novel-approaches-94445/private; O=/var/tmp/realism-94445/4d/out
cd $S
for n in palletjack_yellow drum_rusty rock_mossy; do
  [ -f $O/${n}_sam3d.npz ] || $P -W ignore fourd_obj.py $O/${n}_sam3d.npz --image /var/tmp/realism-94445/4d/inputs/$n.png 2>&1 | grep -v INFO | tail -3
  [ -f $O/${n}_sam3d_gs.npz ] || $P -W ignore sam3d_gscolor.py $O/${n}_sam3d.npz $O/${n}_sam3d_gs.npz 2>&1 | grep GSCOLOR
done
echo JOBDONE
