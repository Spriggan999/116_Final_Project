#!/usr/bin/env bash
# CMA-ES baseline on the same pool (96 training flights, 27 held-out for early stopping), linear policy, zero start
cd /var/tmp/realism-94445/wm
LEARN_BIN=/var/tmp/realism-94445/wm/cmabin LEARN_WORKERS=6 /home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python \
  /home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/worldmodel/tools/search.py \
  policy --lin --harm 1 --train poolfeeds/train --val poolfeeds/held --val-every 1 --iters 10 --popsize 8 --sigma 0.5 \
  --out cma/lin_cma.txt > cma/log.txt 2>&1
