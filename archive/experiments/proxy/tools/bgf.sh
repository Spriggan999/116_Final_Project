#!/usr/bin/env bash
# F: sims -> vins+5's 5 members (no k1), real -> e4x0+k1's 4 members (mf40, spx, w13, z26 with k1); G1R: sims -> G1's MF+16 members, real -> e4x0+k1 members
cd /var/tmp/realism-94445/proxy
D5=("" "-DMAX_FEATS=40" "-DSIG_PX=0.8" "-DWIN=13" "-DDPF_Z0=2.6")
E4=("-DMAX_FEATS=40 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3" "-DSIG_PX=0.8 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3" "-DWIN=13 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3" "-DDPF_Z0=2.6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3")
M16=("-DMAX_FEATS=48 -DPIPE_CAP=1.265e6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3" "-DMAX_FEATS=56 -DPIPE_CAP=1.275e6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3" "-DSIG_PX=0.8 -DMAX_FEATS=48 -DPIPE_CAP=1.265e6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3" "-DWIN=13 -DMAX_FEATS=48 -DPIPE_CAP=1.235e6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3" "-DDPF_Z0=2.6 -DMAX_FEATS=48 -DPIPE_CAP=1.265e6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3")
export ENS_GATE=s,s,s,s,s,r,r,r,r ENS_MEM=268435456
bash tools/bens.sh wasm gF 6.0f "${D5[@]}" "${E4[@]}" &
bash tools/bens.sh wasm gG1R 6.0f "${M16[@]}" "${E4[@]}" &
bash tools/bens.sh host gF 6.0f "${D5[@]}" "${E4[@]}" &
bash tools/bens.sh host gG1R 6.0f "${M16[@]}" "${E4[@]}" &
wait; echo GF BUILT
