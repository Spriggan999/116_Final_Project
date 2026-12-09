#!/bin/bash
# plog.sh NAME... : VINS_PLOG PL lines of host_vhik_NAME on the 15 fit feeds -> hik/plog/NAME/<feed>.pl ; resumable
H=/var/tmp/realism-94445/hik
for n in "$@"; do for fd in $(cat /var/tmp/realism-94445/fuelwork/r2/fitfeeds.txt); do echo "$n $fd"; done; done | \
xargs -P ${J:-6} -n 2 sh -c 'o='$H'/plog/$0/$(basename $1).pl; [ -s $o ] && exit 0; mkdir -p $(dirname $o); VINS_PLOG=1 /tmp/learned-94445/bin/host_vhik_$0 $1 2>&1 >/dev/null | grep "^PL " > $o.tmp; mv -f $o.tmp $o'
