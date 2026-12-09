#!/usr/bin/env bash
# evaluate models on all s5 feeds present (resumable: rep.py skips finished runs). Loops until gen done marker + one final pass.
cd /var/tmp/realism-94445/proxy; source /var/tmp/realism-94445/enc/tools/env.sh
export PX_FEEDS=/dev/shm/proxy/ready
ready() {  # symlink only finished flights (done marker written after feed + backup)
  for m in done/s5-*; do case $m in *.failed) continue;; esac; b=$(basename $m); set=${b%%--*}; st=${b#*--}
    for d in /dev/shm/proxy/feeds/$set/sim-$st-*; do [ -d $d ] || continue; mkdir -p $PX_FEEDS/$set; ln -sfn $d $PX_FEEDS/$set/$(basename $d); done; done; }
BINS="g2_v4 g2_v4_n1 g2_D sf_v3sm15_n1 g2_DmMP g2_DmMP_n1 or_or_Dt3 or_or_Dt3_n1 or_or_k1 or_or_k1_n1 or_or_t3k1 or_or_t3k1_n1 sf_px_e4k1 sf_px_e4k1_n1 sf_px_e4t3k1 sf_px_e4t3k1_n1 ${EXTRA_BINS}"
while true; do
  last=0; [ -f logs/gen.alldone ] && last=1
  ready; SETS=$(ls $PX_FEEDS | grep '^s5-' | tr '\n' ' ')
  [ -n "$SETS" ] && nice -n 5 $PY tools/rep.py $BINS --phases 0 3 7 13 --sets $SETS --workers ${W:-10} >> logs/s5run.txt 2>&1
  echo "pass $(date +%T) sets: $SETS" >> logs/s5run.txt
  [ $last = 1 ] && break; sleep 120
done; echo S5RUN DONE >> logs/s5run.txt
