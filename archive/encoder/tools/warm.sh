# compiles the two aa-4 world headers outside the GPU lock (CPU compile, then a 2 s render: < 2 min, < 3 GB GPU)
cd /var/tmp/realism-94445/enc; source tools/env.sh
env $(cat tools/knobs_v8_default.txt) $PY tools/gen_dense.py --out data/shards/_warm --source warm_a --domain room --scene hssd-train:1 --tier v8m --yaw v8 --aa 4 --dur 4 --period 40 --expo 0.4,1.6 --seed 5 --extra CONNECTION_DISTANCE=4.0
$PY tools/gen_dense.py --out data/shards/_warm --source warm_b --domain room --scene hssd-train:1 --tier task --yaw '' --aa 4 --dur 4 --period 40 --fov 97.5 --seed 6 --extra CONNECTION_DISTANCE=4.0
echo WARM_DONE
