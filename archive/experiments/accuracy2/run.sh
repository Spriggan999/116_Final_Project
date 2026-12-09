#!/usr/bin/env bash
# run.sh LOGNAME ev.py-args...  (inside tmux; appends to logs/LOGNAME.txt)
source /var/tmp/realism-94445/enc/tools/env.sh; cd /var/tmp/realism-94445/accuracy2; L=$1; shift
$PY -I tools/ev.py "$@" > logs/$L.txt 2>&1; echo DONE >> logs/$L.txt
