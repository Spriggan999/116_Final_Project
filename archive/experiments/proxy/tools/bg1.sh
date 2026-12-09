#!/usr/bin/env bash
# G1: rig-gated 10-member ensemble: sims (T_cam_imu t == 0) -> MF+16 all members; real -> D+k1 members
cd /var/tmp/realism-94445/proxy
M=("-DMAX_FEATS=48 -DPIPE_CAP=1.265e6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3" "-DMAX_FEATS=56 -DPIPE_CAP=1.275e6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3" "-DSIG_PX=0.8 -DMAX_FEATS=48 -DPIPE_CAP=1.265e6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3" "-DWIN=13 -DMAX_FEATS=48 -DPIPE_CAP=1.235e6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3" "-DDPF_Z0=2.6 -DMAX_FEATS=48 -DPIPE_CAP=1.265e6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3"
   "-DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3" "-DMAX_FEATS=40 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3" "-DSIG_PX=0.8 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3" "-DWIN=13 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3" "-DDPF_Z0=2.6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3")
export ENS_GATE=s,s,s,s,s,r,r,r,r,r ENS_MEM=268435456
bash tools/bens.sh wasm g1 6.0f "${M[@]}" & bash tools/bens.sh host g1 6.0f "${M[@]}" & wait
echo G1 BUILT
