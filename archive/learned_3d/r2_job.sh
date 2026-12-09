#!/bin/bash
# Resumable queue for round 2 (SAM 2 masks -> SAM 3D / 4DAnything -> Gaussian recolour -> GLB).
#   setsid nohup bash r2_job.sh QUEUE_FILE >> /var/tmp/realism-94445/4d/logs/r2_job.log 2>&1 &
# QUEUE lines: name|image PATH.png            (SAM 3D, single view)
#              name|frames DIR [maxF] [canon]  (4DAnything)
#              then GLB conversion: name|glb HEIGHT KIND URL...   (Blender, ig venv)
# Each step is skipped when its output exists.
P=/var/tmp/realism-94445/4d/venv/bin/python; B=/var/tmp/realism-94445/ig/venv/bin/python
S=/var/tmp/novel-approaches-94445/private; O=/var/tmp/realism-94445/4d/r2/out; G=/var/tmp/realism-94445/4d/r2/glb
mkdir -p $O $G; cd $S
while IFS='|' read -r name spec; do
  [ -z "$name" ] && continue; [[ "$name" == \#* ]] && continue
  set -- $spec; kind=$1; shift
  case $kind in
    image)
      [ -f $O/$name.npz ] || $P -W ignore fourd_obj.py $O/$name.npz --image "$1" 2>&1 | grep -E "FOURD|Error|error" | cut -c1-400 ;;
    frames)
      [ -f $O/$name.npz ] || $P -W ignore fourd_obj.py $O/$name.npz --frames "$1" --max-frames ${2:-8} --canonical ${3:-0} --4d 2>&1 | grep -E "FOURD|Error|error" | cut -c1-400 ;;
    glb)
      h=$1; k=$2; shift 2
      [ -f $G/$name.glb ] || $B l3d_to_glb.py $O/${name}_gs.npz $G/$name.glb --name $name --height $h --kind $k --src "$*" --licence "CC0/PD input photos; SAM 3D Objects / 4DAnything output (SAM License)" 2>&1 | grep -E "^GLB|wrote|rror" | tail -2
      continue ;;
  esac
  [ -f $O/$name.npz ] && { [ -f $O/${name}_gs.npz ] || $P -W ignore sam3d_gscolor.py $O/$name.npz $O/${name}_gs.npz 2>&1 | grep -E "GSCOLOR|rror" | cut -c1-200; }
  echo "STEP $name done $(date +%T)"
done < "$1"
echo "JOBDONE $1 $(date +%T)"
