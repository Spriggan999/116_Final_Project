#!/usr/bin/env bash
# MF+16 all: every D member with MAX_FEATS +16 at its own PIPE_CAP (base member = existing sf_mv_mf48c_k)
cd /var/tmp/realism-94445/proxy
J=("host|mv_m56_k|-DMAX_FEATS=56 -DPIPE_CAP=1.275e6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3" "host|mv_m56_k_n1|-DMAX_FEATS=56 -DPIPE_CAP=1.275e6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3 -DDET_RR0=1"
   "host|mv_spx48_k|-DSIG_PX=0.8 -DMAX_FEATS=48 -DPIPE_CAP=1.265e6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3" "host|mv_spx48_k_n1|-DSIG_PX=0.8 -DMAX_FEATS=48 -DPIPE_CAP=1.265e6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3 -DDET_RR0=1"
   "host|mv_w1348_k|-DWIN=13 -DMAX_FEATS=48 -DPIPE_CAP=1.235e6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3" "host|mv_w1348_k_n1|-DWIN=13 -DMAX_FEATS=48 -DPIPE_CAP=1.235e6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3 -DDET_RR0=1"
   "host|mv_z2648_k|-DDPF_Z0=2.6 -DMAX_FEATS=48 -DPIPE_CAP=1.265e6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3" "host|mv_z2648_k_n1|-DDPF_Z0=2.6 -DMAX_FEATS=48 -DPIPE_CAP=1.265e6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3 -DDET_RR0=1"
   "wasm|mv_m56_k|-DMAX_FEATS=56 -DPIPE_CAP=1.275e6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3" "wasm|mv_w1348_k|-DWIN=13 -DMAX_FEATS=48 -DPIPE_CAP=1.235e6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3"
   "wasm|mv_spx48_k|-DSIG_PX=0.8 -DMAX_FEATS=48 -DPIPE_CAP=1.265e6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3" "wasm|mv_z2648_k|-DDPF_Z0=2.6 -DMAX_FEATS=48 -DPIPE_CAP=1.265e6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3")
printf '%s\n' "${J[@]}" | xargs -P 12 -I{} bash -c 'IFS="|" read k n f <<< "{}"; bash tools/bens.sh $k $n 6.0f "$f"'
echo BUILT
. /var/tmp/realism-94445/enc/tools/env.sh
B="sf_mv_m56_k sf_mv_m56_k_n1 sf_mv_spx48_k sf_mv_spx48_k_n1 sf_mv_w1348_k sf_mv_w1348_k_n1 sf_mv_z2648_k sf_mv_z2648_k_n1"
bash tools/sbv.sh mv_m56_k mv_w1348_k mv_spx48_k mv_z2648_k > logs/sbv16.txt 2>&1 &
$PY tools/mrun.py $B --sims s5-room s5-warehouse-m s5-forest s5-forest-y --phases 0 3 7 13 --real rsel2 rdev2 --rphases 0 50 --workers 12
wait; echo MF16 DONE
