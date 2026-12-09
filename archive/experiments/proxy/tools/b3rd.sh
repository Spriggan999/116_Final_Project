#!/usr/bin/env bash
# 3rd candidate: sims -> mix x10111 (base, spx, w13, z26 at MF+16; mf40 plain k1), real -> e4x0+k1 exactly; XFL inline-threshold=5000 (fl tree)
cd /tmp/claude-94445/s/485853223636/scratchpad/fl
K="-DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3"
MX=("-DMAX_FEATS=48 -DPIPE_CAP=1.265e6 $K" "-DMAX_FEATS=40 $K" "-DSIG_PX=0.8 -DMAX_FEATS=48 -DPIPE_CAP=1.265e6 $K" "-DWIN=13 -DMAX_FEATS=48 -DPIPE_CAP=1.235e6 $K" "-DDPF_Z0=2.6 -DMAX_FEATS=48 -DPIPE_CAP=1.265e6 $K")
E4=("-DMAX_FEATS=40 $K" "-DSIG_PX=0.8 $K" "-DWIN=13 $K" "-DDPF_Z0=2.6 $K")
export XFL="-mllvm -inline-threshold=5000"
ENS_GATE=s,s,s,s,s,r,r,r,r ENS_MEM=268435456 bash bens.sh wasm g3rd 6.0f "${MX[@]}" "${E4[@]}" &
ENS_MEM=268435456 bash bens.sh wasm mix10111x 6.0f "${MX[@]}" &
wait; echo B3RD DONE
