#!/usr/bin/env bash
# single-member host binaries (D pipeline, bens.sh flags) -> /tmp/learned-94445/bin/sf_mb_<member>[_k][_n1]
cd /var/tmp/realism-94445/proxy
declare -A M=( [base]="" [mf40]="-DMAX_FEATS=40" [spx]="-DSIG_PX=0.8" [w13]="-DWIN=13" [z26]="-DDPF_Z0=2.6" [a15]="-DSIG_ACC=0.15" [a20]="-DSIG_ACC=0.2" [a15s3]="-DDPF_SIG=3.0 -DSIG_ACC=0.15" [a15z]="-DSIG_ACC=0.15 -DDPF_Z0=2.6" )
K="-DDKF=1 -DDKF_SQ=0.01 -DDKF_SR=0.3"
jobs=()
for m in base mf40 spx w13 z26 a15 a20 a15s3 a15z; do for n in "" _n1; do
  x=""; [ "$n" = _n1 ] && x="-DDET_RR0=1"
  jobs+=("mb_${m}${n}|${M[$m]} $x")
  case $m in a15s3|a15z) ;; *) jobs+=("mb_${m}_k${n}|${M[$m]} $K $x");; esac
done; done
printf '%s\n' "${jobs[@]}" | xargs -P 14 -I{} bash -c 'j="{}"; n=${j%%|*}; f=${j#*|}; bash tools/bens.sh host $n 6.0f "$f"'
echo BMEM DONE
