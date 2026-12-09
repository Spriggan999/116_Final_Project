L=/var/tmp/realism-94445/real3/logs
until grep -q "QUEUE ABL8 A DONE" $L/q_abl8A.log 2>/dev/null; do sleep 20; done
bash /var/tmp/realism-94445/real3/tools/evalabl8.sh a8mot > $L/evalabl8_A.log 2>&1
until grep -q "QUEUE ABL8 B DONE" $L/q_abl8B.log 2>/dev/null; do sleep 20; done
bash /var/tmp/realism-94445/real3/tools/evalabl8.sh a8scn > $L/evalabl8_B.log 2>&1
