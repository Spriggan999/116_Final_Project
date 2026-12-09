#!/usr/bin/env bash
# idempotent: past agent has no long-running jobs that need restarting; host twins are rebuilt on demand.
U=$(id -u); B=/tmp/learned-$U/bin; mkdir -p $B
[ -x $B/host_past_ref ] || bash /var/tmp/realism-94445/past/src/bld.sh host ref ""
exit 0
