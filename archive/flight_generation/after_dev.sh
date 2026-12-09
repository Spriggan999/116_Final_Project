#!/usr/bin/env bash
# Wait for the dev set, then run the test set (resumable).
until grep -q "ALL DONE" /var/tmp/realism-94445/realdev.log; do sleep 30; done
bash /var/tmp/novel-approaches-94445/private/gen_realtest.sh > /var/tmp/realism-94445/realtest.log 2>&1
