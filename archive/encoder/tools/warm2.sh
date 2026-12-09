# encdata 2026-12-05: rebuild the hyperlux renderer + the three world headers (tiers v8m/yaw, task/nose, host) after the build cache
# (/var/tmp/gated-updates-94445/hyperlux) was deleted. CPU compile outside the GPU lock, then 2 s renders (< 3 GB GPU).
cd /var/tmp/realism-94445/enc; source tools/env.sh; export GEN_BUILD_JOBS=8
G=data/scenes/warehouse8-901-000.glb
env $(cat tools/knobs_v8_default.txt) $PY tools/gen_dense.py --out data/shards/_warm --source warm_a --domain warehouse --scene $G --tier v8m --yaw v8 --aa 4 --dur 2 --period 40 --seed 5 --flights 1 --extra CONNECTION_DISTANCE=4.0
$PY tools/gen_dense.py --out data/shards/_warm --source warm_b --domain warehouse --scene $G --tier task --yaw '' --aa 4 --dur 2 --period 40 --seed 6 --flights 1 --extra CONNECTION_DISTANCE=4.0
env V8_YAW_FREE=1 V8_STOP_P=0 $PY tools/gen_dense.py --out data/shards/_warm --source warm_c --domain warehouse --scene $G --tier host --yaw v8 --aa 4 --dur 2 --period 40 --seed 7 --flights 1 --fov 105 --fovr 30 --extra CONNECTION_DISTANCE=4.0
echo WARM_DONE
