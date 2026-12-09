#!/usr/bin/env bash
# G1 sim side with PIPE_CAP x1.05 (c5) / x1.10 (c10): members sf_mc{5,10}_{0..4}[_n1] (host) + single-member wasm for fuel + host sims runs
cd /var/tmp/realism-94445/proxy
mem() { local a=$1 b=$2 c=$3; echo "-DMAX_FEATS=48 -DPIPE_CAP=$a -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3|-DMAX_FEATS=56 -DPIPE_CAP=$b -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3|-DSIG_PX=0.8 -DMAX_FEATS=48 -DPIPE_CAP=$a -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3|-DWIN=13 -DMAX_FEATS=48 -DPIPE_CAP=$c -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3|-DDPF_Z0=2.6 -DMAX_FEATS=48 -DPIPE_CAP=$a -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3"; }
J=()
for t in "5 1.32825e6 1.33875e6 1.29675e6" "10 1.3915e6 1.4025e6 1.3585e6"; do set -- $t; IFS='|' read -ra M <<< "$(mem $2 $3 $4)"; i=0
  for m in "${M[@]}"; do J+=("host|mc$1_$i|$m" "host|mc$1_${i}_n1|$m -DDET_RR0=1" "wasm|mc$1_$i|$m"); i=$((i+1)); done; done
printf '%s\n' "${J[@]}" | xargs -P 16 -I{} bash -c 'IFS="|" read k n f <<< "{}"; bash tools/bens.sh $k $n 6.0f "$f"'
echo BUILT
. /var/tmp/realism-94445/enc/tools/env.sh
B=$(ls /tmp/learned-94445/bin | grep '^sf_mc' | tr '\n' ' ')
$PY tools/mrun.py $B --sims s5-room s5-warehouse-m s5-forest s5-forest-y --phases 0 3 7 13 --rphases --workers 14 > logs/caprun.txt 2>&1 &
bash tools/sbv3.sh mc5_0 mc5_1 mc5_2 mc5_3 mc5_4 mc10_0 mc10_1 mc10_2 mc10_3 mc10_4 > logs/sbcap.txt 2>&1 &
wait; echo CAP DONE
