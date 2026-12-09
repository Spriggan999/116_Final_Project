#!/usr/bin/env bash
# blocks while the coordinator's GPU pause is active: until enc/data/s3dev2/gen.log says ALL DONE, or 05:15 on 2026-12-05.
E=/var/tmp/realism-94445/enc
until grep -q "=== ALL DONE" $E/data/s3dev2/gen.log 2>/dev/null || [ $(date +%s) -ge $(date -d '2026-12-05 05:15' +%s) ]; do sleep 30; done
