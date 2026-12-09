#!/usr/bin/env bash
# slower / hover / windy training flights (robustness of the learned priors). configs H ldef+hover1, I med, J lfast+hover1, K ldef+hover1+wind1.5
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
P=/var/tmp/novel-approaches-94445/private; L=/var/tmp/realism-94445/learnprior
cd $L; mkdir -p done scenesS
declare -A CF=( [H]="ldef|1|0" [I]="med|0|0" [J]="lfast|1|0" [K]="ldef|1|1.5" )
fly() {  # split scene tag n configs...
  local split=$1 scene=$2 tag=$3 n=$4; shift 4; local c
  for c in "$@"; do
    local mk=done/$split-$tag-$c; [ -f $mk ] || [ -f $mk.crashed ] && continue
    IFS='|' read t hold wind <<< "${CF[$c]}"
    local seed=$(( $(echo -n "$tag$c" | cksum | cut -d' ' -f1) % 900000 + 1000 )) try
    for try in 1 2 3 4; do
      IG_HOLD=$hold IG_WIND=$wind IG_CFG=$c timeout -k 10 900 $PY imugen.py data/$split $t 2.5 $seed $n $scene > logs/last_slow.txt 2>&1
      grep -q "^DONE .* $n\$" logs/last_slow.txt && { touch $mk; echo "$(date +%T) ok $split $tag $c"; break; }
      grep -q "^DONE .* 0\$" logs/last_slow.txt && { echo "all crashed $tag $c"; touch $mk.crashed; break; }
      echo "retry $try $scene $c: $(tail -1 logs/last_slow.txt | cut -c1-150)"; sleep 20
    done
  done
}
glb() { local s=$1 k v; k=$([ $((s%2)) -eq 0 ] && echo warehouse || echo forest); v=$([ $(((s/2)%2)) -eq 0 ] && echo "" || echo 2)
  local f=scenesS/$k$v-$s-000.glb; [ -f $f ] || $PY $P/scenegen$v.py scenesS --kind $k --count 1 --seed $s >/dev/null 2>&1; echo $L/$f; }
pick2() { local h=$(echo -n "$1" | cksum | cut -d' ' -f1); local all=(H I J K); echo ${all[$((h%4))]} ${all[$(((h/4)%4))]} | tr ' ' '\n' | sort -u | tr '\n' ' '; }
for h in $(seq 2 2 59); do fly train ProcTHOR-Train-$h P$h 8 $(pick2 P$h); done
for s in $(seq 3120 3139); do g=$(glb $s); fly train $g G$s 8 $(pick2 G$s); rm -f $g; done
echo "=== SLOW DONE $(date)"
