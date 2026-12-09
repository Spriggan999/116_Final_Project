#!/bin/bash
cd /var/tmp/realism-94445/router
until grep -q ALLDONE dump_log.txt; do sleep 5; done
./run_dumps2.sh
