#!/usr/bin/env bash
# sw.sh "NAME:FLAGS" ... : host twins of cheap5_lean + FLAGS at alignments 3 and 5, dev evals (fd_sNAMEp{3,5}.txt). Resumable.
D=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/cheap5
for v in "$@"; do n=${v%%:*}; f=${v#*:}
  for p in 3 5; do [ -s fd_s${n}p$p.txt ] && continue
    (cd $D && ./build_host.sh s${n}p$p -DLEAN3=1 -DL3PH0=$p $f) && ./evd.sh s${n}p$p
  done
done
