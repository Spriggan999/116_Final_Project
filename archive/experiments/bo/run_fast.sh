#!/usr/bin/env bash
cd /home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/vins_bo
/var/tmp/realism-94445/bo/venv/bin/python -u bo.py fast run --budget ${BUDGET:-100} >> logs/fast_run.txt 2>&1
