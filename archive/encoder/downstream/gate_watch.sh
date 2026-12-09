#!/usr/bin/env bash
# gate_watch.sh: every 120 s, runs gate_check.sh once on (1) every finished teacher side export ckpt/teacher-s-*/side_*/export_meta.json
# (reused, --force) and (2) every finished student v2 checkpoint (--student --force, with its measured fuel). Markers logs/watch-<tag>.done.
# Runs until killed (new teacher/student outputs keep appearing). Relaunch (idempotent):
#   systemd-run --user --scope tmux -L persistent new -d -s enc-down-gate 'bash /var/tmp/realism-94445/enc/downstream/gate_watch.sh'
D=/var/tmp/realism-94445/enc/downstream; E=/var/tmp/realism-94445/enc
declare -A FUEL=([g]=878454 [rgb]=873508 [mix1]=935154 [mix2]=916316)   # measured S1 fuel per evaluation (PROGRESS_encstudent)
while true; do
  for m in $E/ckpt/teacher-s-*/side_*/export_meta.json; do
    [ -f "$m" ] || continue
    sd=$(dirname $m); v=$(basename $(dirname $sd)); T=$v-$(basename $sd | sed 's/^side_//')
    [ -f $D/logs/watch-$T.done ] && continue
    ck=$(python3 -c "import json;print(json.load(open('$m')).get('ckpt','?'))")
    bash $D/gate_check.sh $ck $T --side $sd --force && touch $D/logs/watch-$T.done
  done
  for ch in g rgb mix2 mix1; do
    n=student-S1-$ch-v2; T=$n
    [ -f $D/logs/watch-$T.done ] && continue
    if [ -f $E/ckpt/$n/.done ] && [ -f $E/ckpt/$n/best.pt ]; then
      bash $D/gate_check.sh $E/ckpt/$n/best.pt $T --student --force --fuel ${FUEL[$ch]} && touch $D/logs/watch-$T.done
    fi
  done
  sleep 120
done
