#!/usr/bin/env bash
cd /var/tmp/realism-94445/proxy
bash tools/bens.sh wasm mb_mf40_k 6.0f "-DMAX_FEATS=40 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3" & bash tools/bens.sh wasm mb_spx_k 6.0f "-DSIG_PX=0.8 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3" &
bash tools/bens.sh wasm mb_w13_k 6.0f "-DWIN=13 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3" & bash tools/bens.sh wasm mb_z26_k 6.0f "-DDPF_Z0=2.6 -DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3" & wait
bash tools/sbv.sh mb_mf40_k mb_spx_k mb_w13_k mb_z26_k; echo BPK DONE
