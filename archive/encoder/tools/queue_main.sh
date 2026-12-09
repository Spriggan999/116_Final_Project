#!/usr/bin/env bash
# MAIN render queue: bash queue_main.sh c1 c2 ...   each chunk = one turn on the GPU lock (resumable per gen_dense call)
E=/var/tmp/realism-94445/enc; cd $E
for c in "$@"; do
  [ -f data/queue/$c.finished ] && continue
  touch data/queue/$c.started
  echo "$(date +%T) $c waiting for the GPU lock" >> logs/queue_main.log
  flock $E/gpu.lock bash -c "echo \"\$(date +%T) $c got the lock\" >> logs/queue_main.log; bash data/queue/$c.sh >> logs/$c.log 2>&1"
  grep -q "CHUNK $c DONE" logs/$c.log && touch data/queue/$c.finished
  echo "$(date +%T) $c released the lock" >> logs/queue_main.log
done
