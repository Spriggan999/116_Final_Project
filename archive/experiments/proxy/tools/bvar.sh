#!/usr/bin/env bash
# literature-inspired single-member k1 variants of the base member -> sf_mv_<name>_k[_n1] (host); wasm with WASM=1 -> src/mv_<name>_k.wasm
cd /var/tmp/realism-94445/proxy
K="-DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3"
declare -A V=(
 [w15]="-DWIN=15 -DPIPE_CAP=1.265e6" [w18]="-DWIN=18 -DPIPE_CAP=1.265e6"
 [bfl]="-DBIAS_FLOOR_G=1e-3 -DBIAS_FLOOR_A=0.005" [bfh]="-DBIAS_FLOOR_G=4e-3 -DBIAS_FLOOR_A=0.02"
 [ds15]="-DDPF_SIG=1.5" [ds30]="-DDPF_SIG=3.0" [dq04]="-DDKF_SQ=0.04" [dlh]="-DDPF_ADAPT_LO=1.6 -DDPF_ADAPT_HI=30.0"
 [sv25]="-DSF_V_SIG=0.25" [sv10]="-DSF_V_SIG=1.0"
 [mf48]="-DMAX_FEATS=48 -DPIPE_CAP=1.9e6" [mf64]="-DMAX_FEATS=64 -DPIPE_CAP=2.53e6" [mf48c]="-DMAX_FEATS=48 -DPIPE_CAP=1.265e6"
 [w15h]="-DWIN=15 -DPIPE_CAP=1.75e6" [w18h]="-DWIN=18 -DPIPE_CAP=2.1e6" )
jobs=()
for v in "${!V[@]}"; do
  if [ "$WASM" = 1 ]; then jobs+=("wasm|mv_${v}_k|$K ${V[$v]}")
  else jobs+=("host|mv_${v}_k|$K ${V[$v]}" "host|mv_${v}_k_n1|$K ${V[$v]} -DDET_RR0=1"); fi
done
[ "$WASM" = 1 ] && jobs+=("wasm|mb_base_k|$K")
printf '%s\n' "${jobs[@]}" | xargs -P 16 -I{} bash -c 'IFS="|" read k n f <<< "{}"; bash tools/bens.sh $k $n 6.0f "$f"'
echo BVAR DONE
