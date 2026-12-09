#!/usr/bin/env bash
# extra old big-scene sets (test/s4, report-only) for calibration: v4, D, DmMP x DET 0/1 x phases 0 3 7 13
cd /var/tmp/realism-94445/proxy; source /var/tmp/realism-94445/enc/tools/env.sh
SETS="s4-warehouse s4-forest s3-warehouse-test s3-forest-test yaw-test s3-test"
nice -n 5 $PY tools/rep.py g2_v4 g2_v4_n1 g2_D sf_v3sm15_n1 g2_DmMP g2_DmMP_n1 --phases 0 3 7 13 --sets $SETS --workers 10 > logs/oldx.txt 2>&1; echo DONE >> logs/oldx.txt
