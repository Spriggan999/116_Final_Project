#!/usr/bin/env bash
# ev.sh BIN... : selection sets vs rb
cd /home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches
SETS=${SETS:-s3-dev s3-warehouse-dev s3-forest-dev s4-warehouse}
python3 hosttools/hosteval.py $(for b in "$@"; do echo /var/tmp/acc-94445/bin/host_$b; done) --ref /tmp/learned-94445/bin/host_ll_rbverify --sets $SETS --workers 6 | grep -v "^$"
