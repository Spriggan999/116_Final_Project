cd /var/tmp/realism-94445/drstart/tools; source /var/tmp/realism-94445/enc/tools/env.sh
while [ ! -f ../logs/dump1.done ]; do sleep 20; done
for t in Cdbg Cdbg_n1 Cdbg_n2; do for p in 0 50; do [ -f ../res/nu_${t}_p$p.json ] || RF_PHASE=$p $PY nudump.py $t; done; done
echo ALLDONE > ../logs/nu2.done
