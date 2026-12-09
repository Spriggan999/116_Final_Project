#!/bin/bash
# Infinigen single asset -> OBJ export (baked textures) -> decimated GLB in $IG_ROOT/glb.
#   bash ig_export.sh NAME FACTORY SEED TRIS [TEX]      e.g. bash ig_export.sh rock_boulder1 BoulderFactory 1 8000
IG_ROOT=${IG_ROOT:-/var/tmp/realism-94445/ig}; cd $IG_ROOT/infinigen; . $IG_ROOT/venv/bin/activate
NAME=$1; FAC=$2; SEED=$3; TRIS=$4; TEX=${5:-1024}
OUT=$IG_ROOT/export/$NAME; mkdir -p $OUT
t=$(date +%s)
python -m infinigen_examples.generate_individual_assets --output_folder $OUT -f $FAC -n 1 -D $SEED --render none --export obj --export_texture_res $TEX > $IG_ROOT/logs/export_$NAME.log 2>&1
OBJ=$(find $OUT -name "*.obj" | head -1)
echo "export $NAME: $(( $(date +%s) - t ))s obj=$OBJ"
[ -n "$OBJ" ] || exit 1
python /var/tmp/novel-approaches-94445/private/ig_to_glb.py "$OBJ" $IG_ROOT/glb/$NAME.glb --tris $TRIS --tex 512 2>&1 | tail -1
echo "total $NAME: $(( $(date +%s) - t ))s"
