#!/bin/bash
cd /var/tmp/realism-94445/router
until grep -q ALLDONE2 dump_log.txt; do sleep 5; done
python3 dump.py F f11sg40 f11hf f11cap105 f11cap115 f11cap12 f11hub15 --sets dev rd >> dump_log.txt 2>&1
echo ALLDONE3 >> dump_log.txt
