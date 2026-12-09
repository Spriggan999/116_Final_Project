#!/usr/bin/env bash
# resumable driver: bash go.sh NAME POLICY ITERS [extra args]
cd /var/tmp/realism-94445/wm
n=$1; p=$2; it=$3; shift 3
exec /home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python /home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/worldmodel/tools/run.py loop --name $n --policy $p --iters $it "$@" >> /var/tmp/realism-94445/wm/runs/$n.out 2>&1
