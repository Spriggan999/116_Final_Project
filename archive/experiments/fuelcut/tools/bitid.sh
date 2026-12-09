#!/usr/bin/env bash
# bitid.sh REFBIN CANDBIN : run both host binaries on dev feeds (+ mid-flight starts), compare estimate files byte for byte
FE=/tmp/learned-94445/feeds; O=/tmp/claude-94445/s/485853223636/scratchpad/est; R=$1; C=$2
jobs() {
  for s in s3-dev s3-warehouse-dev s3-forest-dev yaw-dev real2-dev; do for f in $FE/$s/*; do echo "0 $f"; done; done
  for f in /var/tmp/realism-94445/real/feeds/euroc-mh/*; do [ -e $f/frames.g8 ] || [ -e $f/chain.txt ] && echo "0 $f"; done
  for f in $FE/real2-dev/* /var/tmp/realism-94445/real/feeds/euroc-mh/*; do [ -e $f/shape.txt ] && echo "300 $f"; done
}
run() { k=$1; f=$2; n=$(basename $(dirname $f))__$(basename $f)__$k
  VR_SKIP=$k $R $f $O/r_$n.f64 > /dev/null 2>&1; VR_SKIP=$k $C $f $O/c_$n.f64 > /dev/null 2>&1
  if cmp -s $O/r_$n.f64 $O/c_$n.f64 && [ -s $O/r_$n.f64 ]; then echo "SAME $n"; else echo "DIFF $n"; fi; rm -f $O/r_$n.f64 $O/c_$n.f64; }
export -f run; export R C O
jobs | xargs -P 6 -L 1 bash -c 'run $0 $1'
