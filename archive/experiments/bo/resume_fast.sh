#!/usr/bin/env bash
# resume the vins_fast BO after a session end: restore /dev/shm feeds, relink s4-forest, restart the loop in tmux
[ -f /dev/shm/s3/feeds/s3-test/sim-ProcTHOR-Train-191-0001/frames.g8 ] || bash /var/tmp/vit-94445/restore_s3.sh
ln -sfn /var/tmp/realism-94445/s4/feeds/s4-forest /tmp/learned-94445/feeds/s4-forest
tmux -L persistent has-session -t bo_fast 2>/dev/null || systemd-run --user --scope tmux -L persistent new-session -d -s bo_fast /var/tmp/realism-94445/bo/run_fast.sh
