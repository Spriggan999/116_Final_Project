#!/usr/bin/env bash
# launch one gen_dense job under the GPU lock in a persistent tmux: bash gd.sh NAME "ENV=..." args...
E=/var/tmp/realism-94445/enc; name=$1; envs=$2; shift 2
systemd-run --user --scope tmux -L persistent new -d -s $name "cd $E; source tools/env.sh; env $envs flock $E/gpu.lock \$PY tools/gen_dense.py $* > logs/$name.log 2>&1" 2>&1 | tail -1
