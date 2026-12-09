#!/usr/bin/env bash
# run.sh LOG script.py args...  (runs $PY without -I so the env.sh numpy is used; appends DONE)
source /var/tmp/realism-94445/enc/tools/env.sh; cd /var/tmp/realism-94445/realforest; L=$1; shift
$PY "$@" > logs/$L.txt 2>&1; echo DONE >> logs/$L.txt
