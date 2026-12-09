# quick v8 check renders: bash quick8.sh SET SCENE.glb DUR SEED "V8 knobs"
source /var/tmp/realism-94445/real3/tools/render8.sh
export GEN_CAMERA=v8 GEN_FOV=85 GEN_FOVR=25 GEN_GYRO_NOISE=0.5 GEN_WIND=0
env $5 GEN_DUR=$3 bash -c "source /var/tmp/realism-94445/real3/tools/render8.sh; export GEN_CAMERA=v8 GEN_FOV=85 GEN_FOVR=25 GEN_GYRO_NOISE=0.5 GEN_WIND=0; one $1 $2 v8m v8 $4 2 CONNECTION_DISTANCE=4.0"
