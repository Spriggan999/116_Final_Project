#!/usr/bin/env bash
# IMU/GT-only flights for the learned priors. Resumable (done markers). Split by house / scene seed.
# configs: tier[:IG_EXTRA]; speeds (big scenes): A~55 B~60 C~63 D~75? E~95 F~135 m/min
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
P=/var/tmp/novel-approaches-94445/private; L=/var/tmp/realism-94445/learnprior
cd $L; mkdir -p done scenes
declare -A CF=( [A]="hard|" [B]="xfast|" [C]="xxfast|" [D]="xfast|CONNECTION_DISTANCE=8.0" [E]="xfast|CONNECTION_DISTANCE=12.0"
                [F]="x3fast|CONNECTION_DISTANCE=12.0;ROADMAP_SPACING=3.0" [G]="hard|CONNECTION_DISTANCE=12.0" )
fly() {  # split scene tag nflights feeds configs...
  local split=$1 scene=$2 tag=$3 n=$4 fd=$5; shift 5; local c
  for c in "$@"; do
    local mk=done/$split-$tag-$c; [ -f $mk ] && continue
    local t=${CF[$c]%%|*} ex=${CF[$c]#*|}
    local seed=$(( $(echo -n "$tag$c" | cksum | cut -d' ' -f1) % 900000 + 1000 )) try
    for try in 1 2 3 4 5 6; do
      IG_EXTRA="$ex" IG_CFG=$c timeout -k 10 900 $PY imugen.py data/$split $t ${GB:-2.5} $seed $n $scene $fd > logs/last.txt 2>&1
      grep -q "^DONE .* $n\$" logs/last.txt && { touch $mk; echo "$(date +%T) ok $split $tag $c $(grep round logs/last.txt | tail -1 | grep -o 'in [0-9.]*s')"; break; }
      grep -q "^DONE .* 0\$" logs/last.txt && { echo "all crashed $split $tag $c"; touch $mk.crashed; break; }
      echo "retry $try $scene $c: $(tail -1 logs/last.txt | cut -c1-150)"; sleep 20
    done
  done
}
glb() {  # seed -> path (made on demand)
  local s=$1 k v; k=$([ $((s%2)) -eq 0 ] && echo warehouse || echo forest); v=$([ $(((s/2)%2)) -eq 0 ] && echo "" || echo 2)
  local f=scenes/$k$v-$s-000.glb
  [ -f $f ] || $PY $P/scenegen$v.py scenes --kind $k --count 1 --seed $s >/dev/null 2>&1
  echo $L/$f
}
pick3() { local h=$(echo -n "$1" | cksum | cut -d' ' -f1); local all=(A B C D E F G); echo ${all[$((h%7))]} ${all[$(((h/7)%7))]} ${all[$(((h/49)%7))]} | tr ' ' '\n' | sort -u | tr '\n' ' '; }
for h in 96 97 98 99 129 0; do fly val ProcTHOR-Train-$h P$h 4 --feeds A D E; done
for s in $(seq 3500 3511); do [ $(ls done/val-G$s-* 2>/dev/null | wc -l) -ge 3 ] && continue; g=$(glb $s); fly val $g G$s 4 --feeds B E F; rm -f $g; done
for h in $(seq 131 139); do fly test ProcTHOR-Train-$h P$h 4 --feeds A D E; done
for s in $(seq 3700 3711); do [ $(ls done/test-G$s-* 2>/dev/null | wc -l) -ge 3 ] && continue; g=$(glb $s); fly test $g G$s 4 --feeds B E F; rm -f $g; done
for s in $(seq 3000 3089); do c=$(pick3 G$s); [ $(ls done/train-G$s-* 2>/dev/null | wc -l) -ge $(echo $c | wc -w) ] && continue; g=$(glb $s); fly train $g G$s 8 "" $c; rm -f $g; done
for h in $(seq 2 59); do fly train ProcTHOR-Train-$h P$h 8 "" $(pick3 P$h | cut -d' ' -f1-2); done
echo "=== ALL DONE $(date)"
