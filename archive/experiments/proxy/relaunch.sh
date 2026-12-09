#!/usr/bin/env bash
# after a session death: restore feeds, relaunch render + eval jobs (all resumable)
cd /var/tmp/realism-94445/proxy; bash restore_s5.sh
bash /var/tmp/realism-94445/restore_all.sh >/dev/null 2>&1; bash /var/tmp/vit-94445/restore_s3.sh >/dev/null 2>&1; bash /var/tmp/realism-94445/learnprior/restore_yaw.sh >/dev/null 2>&1
T="systemd-run --user --scope tmux -L persistent new-session -d -s"
for p in 0 1; do $T big$p "bash tools/gen_big.sh $p 2 1 16 2>&1 | tee -a logs/big$p.txt"; done
$T whe "bash tools/gen_whe.sh 1 12 2>&1 | tee -a logs/whe.txt"
for p in 0 1 2; do $T scr$p "bash tools/screen.sh $p 3"; done
$T room0 "bash tools/gen_rooms.sh 0 1 2>&1 | tee -a logs/room0.txt"; $T room1 "bash tools/gen_rooms2.sh 2>&1 | tee -a logs/room1.txt"
$T s5run "EXTRA_BINS='g2_DmFAR g2_DmOS g2_DmMOV g2_DmSFV g2_DmDUP' W=10 bash tools/run_s5.sh"
