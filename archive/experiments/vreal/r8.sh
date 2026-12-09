#!/usr/bin/env bash
cd /tmp; P="python3 /var/tmp/realism-94445/vreal/py/pe.py"; E="euroc-mh euroc-long euroc-mh-sim"; R="rd-room-Lnoisy rd-forest-Lnoisy rd-forestig-Lnoisy rd-room-Lhard rd-forest-Lhard rd-warehouse-Lhard rd-room-Lextreme rd-forest-Lextreme rd-warehouse-Lextreme"; S="s3-warehouse-dev s3-forest-dev s3-dev"
until grep -q DONE /var/tmp/realism-94445/vreal/r7.txt; do sleep 10; done
{ for b in iad iada; do
  $P cmp base2 '' $b '' $E $R
  $P cmp base2 'VR_VIB=3 VR_VIBF=87' $b 'VR_VIB=3 VR_VIBF=87' $S
  $P cmp base2 'VR_AN=0.5' $b 'VR_AN=0.5' $S
done; } > /var/tmp/realism-94445/vreal/r8.txt 2>&1
echo DONE >> /var/tmp/realism-94445/vreal/r8.txt
