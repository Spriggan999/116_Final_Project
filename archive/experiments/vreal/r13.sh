#!/usr/bin/env bash
cd /tmp; P="python3 /var/tmp/realism-94445/vreal/py/pe.py"
R="real2-dev euroc-mh euroc-long"; Y="yaw-dev s3-warehouse-dev s3-forest-dev"
{ echo "== unperturbed real"; for b in tdn03 tdy rse; do $P cmp base2 '' $b '' $R; done
  echo "== unperturbed sim proxy"; for b in tdn03 tdy rse; do $P cmp base2 '' $b '' $Y; done
  echo "== td -20/-40 on yaw-dev + real2"; for td in -0.02 -0.04; do for b in tdn03 tdy; do $P cmp base2 "VR_TD=$td" $b "VR_TD=$td" yaw-dev real2-dev; done; done
  echo "== RS"; for e in "VR_RS=0.03" "VR_RS=0.02 VR_TD=-0.02"; do $P cmp base2 "$e" rse "$e" yaw-dev euroc-mh; $P cmp base2 "$e" tdn03 "$e" yaw-dev euroc-mh; done
} > /var/tmp/realism-94445/vreal/r13.txt 2>&1
echo DONE >> /var/tmp/realism-94445/vreal/r13.txt
