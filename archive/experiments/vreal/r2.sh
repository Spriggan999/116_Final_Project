#!/usr/bin/env bash
cd /tmp; P="python3 /var/tmp/realism-94445/vreal/py/pe.py"; E="euroc-mh euroc-long euroc-mh-sim"; S="s3-warehouse-dev s3-forest-dev s3-dev"
{ for b in sg02 sg007 sa10 sg02sa10; do $P cmp base '' $b '' $E $S; done; } > /var/tmp/realism-94445/vreal/r2.txt 2>&1
echo DONE >> /var/tmp/realism-94445/vreal/r2.txt
