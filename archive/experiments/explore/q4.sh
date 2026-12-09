cd /var/tmp/realism-94445/explore; source sets.sh; source /var/tmp/realism-94445/enc/tools/env.sh
until [ -f logs/lk3.done ]; do sleep 20; done
for m in aclean gclean; do for s in $SETS; do $PY an/mkfm.py $m $s; done; done
for m in aclean gclean; do FM_FEEDS=/tmp/ex-94445/fm/$m nice -n 5 bash run.sh fm_$m tools/rep_fm.py ex_k1 --phases 0 7 --sets $SETS --workers 8 --tag _$m; done
for m in aclean gclean; do REF=k1_p07 bash tools/cmpD.sh ${m}_avg2 ex_k1_${m}_p0 ex_k1_${m}_p7; done > logs/fm_cmp.txt 2>&1
echo > logs/fm.done
