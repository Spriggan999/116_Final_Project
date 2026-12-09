#!/usr/bin/env bash
# real3 evaluation of the v7 sets (resumable / cached): bash eval7.sh
R=/var/tmp/realism-94445/real3; PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
OS=/tmp/learned-94445/bin/host_vhix_vfy_os; DUP=/tmp/learned-94445/bin/host_vreal_vfy_dup
A=$R/tools/apply7.sh
bash $A v7c-dev v7-dev all 7
bash $A v7c-test v7-test all 7
bash $A v7c-dev v7-dev-img optics,vig,ae,tone,noise 7
bash $A v7c-dev v7-dev-imu vib,td,mount 7
bash $A v7c-dev v7-dev-drop drop 7
bash $A v7c-dev v7-dev-cal calib 7
bash $A v7c-dev v7-dev-nodrop optics,vig,ae,tone,noise,vib,td,mount,calib 7
[ -z "$SKIP_V6B" ] && [ -d $R/feeds/v6b-dev ] && bash $A v6b-dev v6b-dev-s all 7
$PY $R/tools/realstats.py run $(for s in v7c-dev v7-dev v7c-test v7-test $([ -z "$SKIP_V6B" ] && echo v6b-dev v6b-dev-s); do [ -d $R/feeds/$s ] && echo $R/feeds/$s; done) --workers 10 > /dev/null
cd /var/tmp/realism-94445/vreal
SETS="r3-v7c-dev r3-v7-dev r3-v7-dev-img r3-v7-dev-imu r3-v7-dev-drop r3-v7-dev-cal r3-v7-dev-nodrop r3-v7c-test r3-v7-test"
[ -z "$SKIP_V6B" ] && [ -d $R/feeds/v6b-dev ] && SETS="$SETS r3-v6b-dev r3-v6b-dev-s"
echo "== os101 per set"; $PY py/pe.py run $OS '' $SETS --w 10
echo "== dup per set"; $PY py/pe.py run $DUP '' $SETS --w 10
echo "== paired: sensor layer (all) vs clean, os101"; $PY py/pe.py cmp $OS '' $OS '' r3-v7c-dev --w 10 >/dev/null
for v in v7-dev v7-dev-img v7-dev-imu v7-dev-drop v7-dev-cal v7-dev-nodrop; do $PY $R/tools/paired.py $OS r3-v7c-dev $OS r3-$v; done
$PY $R/tools/paired.py $OS r3-v7c-test $OS r3-v7-test
echo "== paired: dup vs os101"; for s in r3-v7c-dev r3-v7-dev r3-v7c-test r3-v7-test r3-v7-dev-drop r3-v7-dev-nodrop; do $PY $R/tools/paired.py $OS $s $DUP $s; done
echo "== Sim3 / scale (os101)"; $PY /var/tmp/realism-94445/real2/tools/evalreal.py $OS --sets $SETS --workers 10
echo EVAL7 DONE
