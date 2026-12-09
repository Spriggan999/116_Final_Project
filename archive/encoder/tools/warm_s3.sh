# precompile the gen_stage3_glb world (blur camera) OUTSIDE the GPU lock; killed by the caller once rendering starts
export VIOBENCH_CACHE=/var/tmp/realism-94445/enc/cache/vcache COMPILER_PATH=/usr/bin GEN_OUT_ROOT=/dev/shm/s3/warm GEN_SPOOL=/dev/shm/s3/warm/spool
mkdir -p $GEN_SPOOL
exec /home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python /var/tmp/novel-approaches-94445/private/gen_stage3_glb.py warmtest hard 2.5 1 1 /var/tmp/realism-94445/enc/data/s3dev2/scenes/warehouse-121-000.glb
