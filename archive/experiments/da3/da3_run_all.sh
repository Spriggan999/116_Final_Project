#!/bin/bash
# Resumable driver: re-launch after a session kill (each episode output is cached; done ones are skipped).
cd /var/tmp/realism-94445/da3
PY=/var/tmp/realism-94445/da3/venv/bin/python; R=/var/tmp/novel-approaches-94445/private/da3_run.py
E=$(ls /var/tmp/realism-94445/real/eps/euroc-mh/*.zip); S=$(ls /var/tmp/realism-94445/s3real/keepzips/*.zip)
$PY $R $E --chunk 36 --overlap 0 --anchors 16 >> run_anchor.log 2>&1
$PY $R $S --chunk 36 --overlap 0 --anchors 16 >> run_anchor.log 2>&1
$PY $R $E $S --chunk 48 --overlap 16 >> run_c48b.log 2>&1
