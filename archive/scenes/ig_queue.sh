#!/bin/bash
# Run Infinigen jobs one at a time (RAM: only one Blender process).
#   bash ig_queue.sh JOBFILE      JOBFILE: one shell command per line (run in $IG_ROOT with the venv active)
IG_ROOT=${IG_ROOT:-/var/tmp/realism-94445/ig}; cd $IG_ROOT; . venv/bin/activate
P=/var/tmp/novel-approaches-94445/private
while IFS= read -r cmd; do
  [ -z "$cmd" ] && continue; [[ "$cmd" == \#* ]] && continue
  echo "=== $(date +%T) START $cmd"
  t=$(date +%s); eval "$cmd"; rc=$?
  echo "=== $(date +%T) END rc=$rc $(( $(date +%s) - t ))s $cmd"
done < "$1"
echo "=== QUEUE DONE"
