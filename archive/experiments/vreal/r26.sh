#!/usr/bin/env bash
cd /tmp; P="python3 /var/tmp/realism-94445/vreal/py/pe.py"
python3 -u /var/tmp/realism-94445/vreal/py/pe.py cmp base3 '' vreal_td_dup4 '' s3-test s3-warehouse-test s3-forest-test s4-warehouse s4-forest agile-hard-test agile-xfast-test fresh-hard fresh-xfast heldout test2-hard test2-xfast yaw-test real2-test --w 6 > /var/tmp/realism-94445/vreal/r26.txt 2> /var/tmp/realism-94445/vreal/r26.err
echo "EXIT $?" >> /var/tmp/realism-94445/vreal/r26.txt
