#!/usr/bin/env bash
# host ensembles for s5: px_D (check vs g2_D), px_e4k1 (D minus base + DKF k1), px_e4t3k1 (same, RTRIG 3); _n1 = DET_RR0 1
cd /var/tmp/realism-94445/proxy
K="-DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3"
M4=("-DMAX_FEATS=40" "-DSIG_PX=0.8" "-DWIN=13" "-DDPF_Z0=2.6")
b4() { local n=$1 rt=$2 x=$3; bash tools/bens.sh host $n $rt "${M4[0]} $x" "${M4[1]} $x" "${M4[2]} $x" "${M4[3]} $x"; }
bash tools/bens.sh host px_D 6.0f "" "-DMAX_FEATS=40" "-DSIG_PX=0.8" "-DWIN=13" "-DDPF_Z0=2.6" &
b4 px_e4k1 6.0f "$K" &
b4 px_e4k1_n1 6.0f "$K -DDET_RR0=1" &
b4 px_e4t3k1 3.0f "$K" &
b4 px_e4t3k1_n1 3.0f "$K -DDET_RR0=1" &
wait; echo BUILT
