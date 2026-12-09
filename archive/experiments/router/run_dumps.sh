#!/bin/bash
cd /var/tmp/realism-94445/router
python3 dump.py A s3 f40 sig08 win13 dz26 ds24 cap145 kfp025 --sets dev rd >> dump_log.txt 2>&1
python3 dump.py C sg40 sg40v6 gap20 hf big grow room kfp05 flf f11 --sets dev rd >> dump_log.txt 2>&1
python3 dump.py B out18 cap170 cap160 vp4 cap150 cap140 f28 grid --sets dev rd >> dump_log.txt 2>&1
echo ALLDONE >> dump_log.txt
