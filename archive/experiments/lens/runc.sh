#!/usr/bin/env bash
# runc.sh LIST SETS... : run every candidate in LIST (name|flags) that is not yet done
L=$1; shift
while IFS='|' read -r n f; do
  [ -z "$n" ] && continue
  c=$(ls /var/tmp/lens-94445/est/$n 2>/dev/null | grep -c npy)
  python3 /var/tmp/lens-94445/lens.py run "$n" "$f" "$@" 2>&1 | tail -2
done < $L
