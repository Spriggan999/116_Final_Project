#!/usr/bin/env bash
# sequential queue (resumable: each loop resumes from its state.json)
cd /var/tmp/realism-94445/wm
bash go.sh net net 4 --policy-steps 300 --lr 3e-3
bash go.sh lin_r1 lin 3 --seed 1
