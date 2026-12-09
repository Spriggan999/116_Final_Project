# runlog.sh BIN SET... : stderr logs into logs_si1/<set>__<flight>.log (skip existing)
B=$1; shift
for s in "$@"; do for d in /tmp/learned-94445/feeds/$s/*/; do n=$(basename $d); o=logs_si1/${s}__$n.log; [ -s $o ] || echo "$B $d $o"; done; done | xargs -P 6 -L 1 sh -c '$0 $1 2>$2 >/dev/null'
