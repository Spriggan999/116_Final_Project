#!/bin/bash
cd /var/tmp/realism-94445/router
python3 dump.py D f11f40 f11sig08 f11win13 f11dz26 f11ds24 f11kfp025 --sets dev rd >> dump_log.txt 2>&1
python3 dump.py E f11out18 f11vp4 f11f28 f11grid f11kfp05 f11c10 --sets dev rd >> dump_log.txt 2>&1
echo ALLDONE2 >> dump_log.txt
