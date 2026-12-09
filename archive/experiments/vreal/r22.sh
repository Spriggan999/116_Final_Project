#!/usr/bin/env bash
cd /tmp; P="python3 /var/tmp/realism-94445/vreal/py/pe.py"
until grep -q CHAIN_DONE /var/tmp/realism-94445/vreal/PROGRESS.txt; do sleep 15; done
{ echo "== natural repeats in simulated dev/train flights (16)"; for b in duph dup tdduph; do $P cmp base3 '' $b '' vreal-natdup-dev --pf; done
} > /var/tmp/realism-94445/vreal/r22.txt 2>&1
echo DONE >> /var/tmp/realism-94445/vreal/r22.txt
