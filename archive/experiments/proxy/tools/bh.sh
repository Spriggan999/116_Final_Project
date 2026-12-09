#!/usr/bin/env bash
# H1 (MF+24), H2 (MF+32), H4 (MF+16 with z26 -> DPF_SIG 3.0 @48) sim-side members (k1) + sim-ensemble wasm/host for fuel
cd /var/tmp/realism-94445/proxy
mem() { local f=$1; echo "-DMAX_FEATS=$((32+f)) -DPIPE_CAP=1.265e6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3|-DMAX_FEATS=$((40+f)) -DPIPE_CAP=1.275e6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3|-DSIG_PX=0.8 -DMAX_FEATS=$((32+f)) -DPIPE_CAP=1.265e6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3|-DWIN=13 -DMAX_FEATS=$((32+f)) -DPIPE_CAP=1.235e6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3|-DDPF_Z0=2.6 -DMAX_FEATS=$((32+f)) -DPIPE_CAP=1.265e6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3"; }
J=()
for f in 24 32; do IFS='|' read -ra M <<< "$(mem $f)"; i=0
  for m in "${M[@]}"; do J+=("host|mh${f}_$i|$m" "host|mh${f}_${i}_n1|$m -DDET_RR0=1"); i=$((i+1)); done
done
D30="-DDPF_SIG=3.0 -DMAX_FEATS=48 -DPIPE_CAP=1.265e6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3"; J+=("host|mh4_ds30|$D30" "host|mh4_ds30_n1|$D30 -DDET_RR0=1")
printf '%s\n' "${J[@]}" | xargs -P 16 -I{} bash -c 'IFS="|" read k n f <<< "{}"; bash tools/bens.sh $k $n 6.0f "$f"'
echo MEMBERS BUILT
IFS='|' read -ra M24 <<< "$(mem 24)"; IFS='|' read -ra M32 <<< "$(mem 32)"; IFS='|' read -ra M16 <<< "$(mem 16)"
bash tools/bens.sh wasm sh24 6.0f "${M24[@]}" & bash tools/bens.sh wasm sh32 6.0f "${M32[@]}" &
bash tools/bens.sh wasm sh4 6.0f "${M16[0]}" "${M16[1]}" "${M16[2]}" "${M16[3]}" "$D30" &
bash tools/bens.sh host sh24 6.0f "${M24[@]}" & bash tools/bens.sh host sh32 6.0f "${M32[@]}" &
bash tools/bens.sh host sh4 6.0f "${M16[0]}" "${M16[1]}" "${M16[2]}" "${M16[3]}" "$D30" &
ENS_TRIM=1 bash tools/bens.sh host sh3 6.0f "${M16[@]}" &
wait; echo ENS BUILT
