#!/bin/bash
# Resumable driver 2: denser sampling check (stride 2 = 10 Hz) on the hardest flights, then sequential-chaining baseline.
cd /var/tmp/realism-94445/da3
PY=/var/tmp/realism-94445/da3/venv/bin/python; R=/var/tmp/novel-approaches-94445/private/da3_run.py
E=$(ls /var/tmp/realism-94445/real/eps/euroc-mh/*.zip); S=$(ls /var/tmp/realism-94445/s3real/keepzips/*.zip)
$PY $R /var/tmp/realism-94445/real/eps/euroc-mh/euroc-MH_05_difficult-00.zip /var/tmp/realism-94445/s3real/keepzips/sim-warehouse2-211-000-0000.zip --stride 2 --chunk 36 --overlap 0 --anchors 16 >> run_s2.log 2>&1
$PY $R $E $S --chunk 48 --overlap 16 >> run_c48b.log 2>&1
