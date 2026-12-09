#!/usr/bin/env bash
# usage: run.sh NAME [fit.py args]   (logs student/diag/logs/NAME.log)
E=/var/tmp/realism-94445/enc; cd $E; export PYTHONPATH="${PYTHONPATH:-}"; source tools/env.sh; export PYTHONPATH=$E/pydeps:$E:$PYTHONPATH
mkdir -p student/diag/logs; n=$1; shift
nice -n 5 $PY student/diag/fit.py $n "$@" > student/diag/logs/$n.log 2>&1
