#!/bin/bash
# build_pool.sh host|wasm NAME [--fuse F] m1 m2 ... (pool member names; prefix w<i>: for weight class) -> host_vr_NAME / w/NAME.wasm
cd /var/tmp/realism-94445/router
kind=$1; name=$2; shift 2
S3="-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2"
args=()
if [ "$1" = --fuse ]; then args+=(--fuse "$2"); shift 2; fi
for m in "$@"; do pre=""; mm=$m; if [[ $m =~ ^(w[0-9]+:)(.*)$ ]]; then pre=${BASH_REMATCH[1]}; mm=${BASH_REMATCH[2]}; fi
  fl=$(grep "^$mm|" pool.txt | head -1 | cut -d'|' -f2-); grep -q "^$mm|" pool.txt || { echo "no member $mm"; exit 1; }
  args+=("$pre$S3 $fl $EXTRA"); done
VR=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/vins_router
$VR/build_ens.sh $kind $name "${args[@]}" 2>&1 | grep -i error
[ $kind = wasm ] && \mv -f $VR/$name.wasm w/
true
