#!/bin/bash
# after.sh WASM...: wait until no sandbox_eval runs, then sb.sh
while pgrep -f "sandbox_eval.py" > /dev/null; do sleep 5; done
bash /var/tmp/realism-94445/fuelwork/tools/sb.sh "$@"
