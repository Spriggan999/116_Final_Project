#!/usr/bin/env bash
# (re)build the diagnostic caches in /dev/shm (wiped when the user's sessions end). Idempotent.
E=/var/tmp/realism-94445/enc; cd $E
export PYTHONPATH="${PYTHONPATH:-}"; source tools/env.sh; export PYTHONPATH=$E/pydeps:$E:$PYTHONPATH
mkdir -p /dev/shm/encstudent-diag
for s in "val 1536" "heldout 768" "train 6000"; do set -- $s
  [ -f /dev/shm/encstudent-diag/$1.pt ] || nice -n 5 $PY student/diag/make_cache.py /dev/shm/encstudent-diag/$1.pt $1 $2 > student/logs/diag_cache_$1.log 2>&1; tail -2 student/logs/diag_cache_$1.log
done
