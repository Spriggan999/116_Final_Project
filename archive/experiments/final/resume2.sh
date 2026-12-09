#!/usr/bin/env bash
# pass 2: wait for pass 1, drop failed runs, refill missing trajectories (run.py skips finished files)
cd /var/tmp/realism-94445/final; source ../enc/tools/env.sh
until grep -q ALLDONE logs/runall.txt || ! tmux -L persistent has-session -t fin 2>/dev/null; do sleep 20; done
$PY tools/validate.py --delete > logs/validate1.txt 2>&1
find /tmp/fin-94445/traj -name '*.part.npy' -delete; rm -f /tmp/fin-94445/tmp-*
W=14 nice -n 10 ./runall.sh k1 k2 k3 k4 m1 m2 m3 m4 m0 k0 >> logs/runall2.txt 2>&1
$PY tools/validate.py > logs/validate2.txt 2>&1; echo ALLDONE2 >> logs/runall2.txt
