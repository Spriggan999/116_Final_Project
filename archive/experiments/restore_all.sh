#!/usr/bin/env bash
# After a reboot (/tmp and /dev/shm wiped): recreate /tmp/learned-<uid>/{feeds,bin} links, restore RAM feed sets, rebuild key host twins.
U=$(id -u); L=/tmp/learned-$U; R=/var/tmp/realism-94445; mkdir -p $L/feeds $L/bin
for s in $(ls $R/feedstore | grep -v -E '\.(sh|log)$'); do ln -sfn $R/feedstore/$s $L/feeds/$s; done
for s in $(ls $R/real3/feeds); do ln -sfn $R/real3/feeds/$s $L/feeds/r3-$s; done
bash $R/real2/tools/make_sets.sh >/dev/null
bash $R/learnprior/restore_yaw.sh >/dev/null
bash /var/tmp/vit-94445/restore_s3.sh >/dev/null
VR=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/vins_real
S3="-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2"
b() { n=$1; O=$2; [ -x $L/bin/host_vreal_$n ] || (cd $VR && ./build_k.sh host $n "$S3 $O" "$S3 -DMAX_FEATS=40 $O" "$S3 -DSIG_PX=0.8 $O" "$S3 -DWIN=13 $O" "$S3 -DDPF_Z0=2.6 $O" >/dev/null 2>&1) || echo "build $n failed"; }
b vfy_os "-DOUT_SCALE=1.01"
b vfy_dup "-DOUT_SCALE=1.01 -DDUP_ON=4 -DDUP_RS=32 -DDUP_HOLD=1"
ln -sfn $L/bin/host_vreal_vfy_os $L/bin/host_vhix_vfy_os
ls $L/feeds | tr '\n' ' '; echo; ls $L/bin
