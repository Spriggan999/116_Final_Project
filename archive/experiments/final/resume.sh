#!/usr/bin/env bash
# resumable: run.py skips finished (atomically written) trajectories
cd /var/tmp/realism-94445/final
find /tmp/fin-94445/traj -name '*.part.npy' -delete; rm -f /tmp/fin-94445/tmp-*
W=14 nice -n 10 ./runall.sh k1 k2 k3 k4 m1 m2 m3 m4 m0 k0 >> logs/runall.txt 2>&1
echo ALLDONE >> logs/runall.txt
