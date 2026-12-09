#!/usr/bin/env bash
# relaunch.sh: restart encdown's tmux jobs if missing (idempotent; called by enc/relaunch_all.sh after a logout). Keep in sync with PROGRESS_encdown.txt.
D=/var/tmp/realism-94445/enc/downstream
start() { tmux -L persistent has-session -t "$1" 2>/dev/null && { echo "$1 running"; return; }
          systemd-run --user --scope -q tmux -L persistent new -d -s "$1" "$2" && echo "$1 started"; }
start enc-down-gate "bash $D/gate_watch.sh"     # gates teacher side_* exports + student v2 ckpts -> GATE_RESULTS.txt (resumable)
