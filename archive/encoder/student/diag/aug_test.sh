#!/usr/bin/env bash
E=/var/tmp/realism-94445/enc; cd $E; export PYTHONPATH="${PYTHONPATH:-}"; source tools/env.sh; export PYTHONPATH=$E/pydeps:$E:$PYTHONPATH
[ -f /dev/shm/encstudent-diag/train_aug.pt ] || DIAG_AUG=1 nice $PY student/diag/make_cache.py /dev/shm/encstudent-diag/train_aug.pt train 6000 > student/logs/diag_cache_aug.log 2>&1
bash student/diag/run.sh s1_aug --student S1 --steps 4000 --threads 4 --train-cache train_aug
