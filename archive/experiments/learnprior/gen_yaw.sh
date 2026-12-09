#!/usr/bin/env bash
# decoupled-yaw flights (autopilot/tracking_yaw.h): yaw target = travel heading + per-segment random offset (+ spin). Resumable.
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
P=/var/tmp/novel-approaches-94445/private; L=/var/tmp/realism-94445/learnprior
cd $L; mkdir -p done scenesY
declare -A CF=( [P]="xfast||3.14159,0" [Q]="xfast|CONNECTION_DISTANCE=12.0|3.14159,0" [R]="x3fast|CONNECTION_DISTANCE=12.0;ROADMAP_SPACING=3.0|3.14159,0.2"
                [S]="hard||0,0.4" [T]="xfast|CONNECTION_DISTANCE=8.0|1.5708,0" )
fly() {  # split scene tag n configs...
  local split=$1 scene=$2 tag=$3 n=$4; shift 4; local c
  for c in "$@"; do
    local mk=done/$split-$tag-$c; [ -f $mk ] || [ -f $mk.crashed ] && continue
    IFS='|' read t ex yw <<< "${CF[$c]}"
    local seed=$(( $(echo -n "$tag$c" | cksum | cut -d' ' -f1) % 900000 + 1000 )) try
    for try in 1 2 3 4; do
      IG_EXTRA="$ex" IG_YAW="$yw" IG_CFG=$c timeout -k 10 900 $PY imugen.py data/$split $t 2.5 $seed $n $scene > logs/last_yaw.txt 2>&1
      grep -q "^DONE .* $n\$" logs/last_yaw.txt && { touch $mk; echo "$(date +%T) ok $split $tag $c"; break; }
      grep -q "^DONE .* 0\$" logs/last_yaw.txt && { echo "all crashed $tag $c"; touch $mk.crashed; break; }
      echo "retry $try $scene $c: $(tail -1 logs/last_yaw.txt | cut -c1-150)"; sleep 20
    done
  done
}
glb() { local s=$1 k v; k=$([ $((s%2)) -eq 0 ] && echo warehouse || echo forest); v=$([ $(((s/2)%2)) -eq 0 ] && echo "" || echo 2)
  local f=scenesY/$k$v-$s-000.glb; [ -f $f ] || $PY $P/scenegen$v.py scenesY --kind $k --count 1 --seed $s >/dev/null 2>&1; echo $L/$f; }
pick() { local h=$(echo -n "$1" | cksum | cut -d' ' -f1); local all=(P Q R S T); echo ${all[$((h%5))]} ${all[$(((h/5)%5))]} | tr ' ' '\n' | sort -u | tr '\n' ' '; }
for h in 96 97 98 99 129 0; do fly valY ProcTHOR-Train-$h P$h 4 P S T; done
for s in $(seq 3500 3511); do g=$(glb $s); fly valY $g G$s 4 P Q R; rm -f $g; done
for h in $(seq 131 139); do fly testY ProcTHOR-Train-$h P$h 4 P S T; done
for s in $(seq 3700 3711); do g=$(glb $s); fly testY $g G$s 4 P Q R; rm -f $g; done
for h in $(seq 2 59); do fly trainY ProcTHOR-Train-$h P$h 8 $(pick P$h); done
for s in $(seq 3000 3089); do g=$(glb $s); fly trainY $g G$s 8 $(pick G$s); rm -f $g; done
echo "=== YAW DONE $(date)"
