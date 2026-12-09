#!/usr/bin/env bash
# r18 -> r19 -> r21 + fuel (r20); restores wiped /dev/shm feeds first
V=/var/tmp/realism-94445/vreal
bash /var/tmp/realism-94445/learnprior/restore_yaw.sh > /dev/null 2>&1; bash /var/tmp/vit-94445/restore_s3.sh > /dev/null 2>&1
bash $V/r18.sh; bash $V/r19.sh
bash $V/r20.sh & bash $V/r21.sh; wait
echo CHAIN_DONE >> $V/PROGRESS.txt
