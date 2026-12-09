#!/usr/bin/env bash
# Idempotent: restore feeds/host twins after a wipe, rebuild realfix host binaries that are missing. Results are cached in est/ (per binary hash).
R=/var/tmp/realism-94445; RF=$R/realfix; B=/tmp/learned-$(id -u)/bin
[ -x $B/host_vreal_vfy_dup ] && [ -d /tmp/learned-$(id -u)/feeds/real2-dev ] || bash $R/restore_all.sh
cd $RF
while read -r name flags; do { [ -z "$name" ] || [ "${name:0:1}" = "#" ]; } && continue; [ -x $B/host_rf_$name ] || ./bld.sh host $name "$flags"; done < builds.txt
echo "relaunch done; rerun the ev.py lines in PROGRESS.txt (cached runs are skipped)"
