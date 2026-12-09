#!/bin/bash
# encteacher jobs to relaunch after a session gap (idempotent; skips existing sessions / finished work).
E=/var/tmp/realism-94445/enc
L() { tmux -L persistent has-session -t "$1" 2>/dev/null && return; systemd-run --user --scope -q tmux -L persistent new -d -s "$1" "$2"; echo "started $1"; }
# v1 final evaluation + side files + W&B (skips finished stages)
grep -q "final pipeline done" $E/logs/teacher-v1-final.log 2>/dev/null || L enc-teacher-final "bash $E/recovery/teacher_v1_final.sh"
# v2 training (run_turn exits 0 when finished -> DONE)
[ -f $E/ckpt/teacher-s-v2/DONE ] || L enc-teacher-v2 "cd $E && bash run_turn.sh configs/teacher-s-v2.yaml 15 --hard-minutes 16; grep -q '^\[done\] step 20000/20000' $E/logs/train-teacher-s-v2.log && touch $E/ckpt/teacher-s-v2/DONE"
grep -q "v2 pipeline done" $E/logs/teacher-v2-pipeline.log 2>/dev/null || L enc-teacher-v2-out "bash $E/recovery/teacher_v2_pipeline.sh"
grep -q "v3 pipeline done\|v3 NOT started" $E/logs/teacher-v3-watch.log 2>/dev/null || L enc-teacher-v3 "bash $E/recovery/teacher_v3_watch.sh"
grep -q "READY (9 sets)" $E/logs/teacher-v3-watch.log 2>/dev/null || L enc-teacher-v3-dev2 "bash $E/recovery/teacher_v3_dev2_fix.sh"
grep -q "v3b pipeline done" $E/logs/teacher-v3b.log 2>/dev/null || L enc-teacher-v3b "bash $E/recovery/teacher_v3b.sh"
[ -f $E/ckpt/teacher-s-v3b/side_last/READY ] || L enc-teacher-v3b-last "bash $E/recovery/teacher_v3b_last.sh"
