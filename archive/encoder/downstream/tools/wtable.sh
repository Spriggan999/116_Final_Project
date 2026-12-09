#!/usr/bin/env bash
# wtable.sh TAG... : weighted_line (area at +0.24 M) for each tag; parallel 6
cd /var/tmp/realism-94445/enc/downstream; source ../tools/env.sh
for t in "$@"; do echo "$t"; done | xargs -P 6 -I{} sh -c "echo \"{}  \$($PY tools/weighted_line.py ref {} 0.24e6)\"" 
