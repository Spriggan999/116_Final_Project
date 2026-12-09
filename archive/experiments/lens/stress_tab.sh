#!/usr/bin/env bash
# stress_tab.sh "ENV..." : rbeval of all pool members on s3dev under the stress -> stress/<tag>.txt (name mean max)
mkdir -p stress; P=$(cat /var/tmp/lens-94445/pool_fuelok.txt); E="$1"; tag=$(echo $E | tr -d ' =')
B=$(for n in $P; do echo -n "/tmp/learned-94445/bin/host_lst_$n "; done)
python3 /var/tmp/rb-94445/rbeval.py $B --sets s3dev --env $E 2>&1 | grep '^ALL' | sed 's/ALL *n= *[0-9]* *| *//' | tr '|' '\n' > stress/$tag.raw
paste <(echo $P | tr ' ' '\n') stress/$tag.raw | awk '{printf "%-14s %8s %8s\n",$1,$2,$4}' > stress/$tag.txt
