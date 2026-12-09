#!/bin/bash
cd /var/tmp/realism-94445/router
python3 dump.py G flff40 flfsig08 flfwin13 flfdz26 f13 f13f40 f13sig08 f13win13 f13dz26 --sets dev rd >> dump_log.txt 2>&1
echo ALLDONE4 >> dump_log.txt
