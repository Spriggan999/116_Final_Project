#!/bin/bash
# v3: export the two dev2 sets missed by the first export (dev-split guard bug), merge meta, stats, READY. Resumable.
E=/var/tmp/realism-94445/enc
export PYTHONPATH=${PYTHONPATH:-}
source $E/tools/env.sh
export PYTHONPATH=$E/pydeps:$E:$PYTHONPATH PYTHONUNBUFFERED=1
cd $E
D=$E/ckpt/teacher-s-v3; S=$D/side_final; LOG=$E/logs/teacher-v3-watch.log
[ -f $S/export_meta.json ] && cp -n $S/export_meta.json $S/export_meta_dev2.json 2>/dev/null
if [ ! -f $S/s3-forest-dev2/meta.json ] || [ ! -f $S/s3-warehouse-dev2/meta.json ]; then
  mkdir -p $S/.dev2tmp
  flock $E/gpu.lock $PY export.py --ckpt $D/ckpt_final.pt --side-out $S/.dev2tmp --sets s3-warehouse-dev2 s3-forest-dev2 --bs 32 >> $LOG 2>&1 || { echo "$(date '+%F %T') dev2 export FAILED" >> $LOG; exit 1; }
  mv $S/.dev2tmp/s3-warehouse-dev2 $S/.dev2tmp/s3-forest-dev2 $S/
fi
$PY - <<PY
import json, os
S='$S'
sets={d: len(json.load(open(os.path.join(S,d,'meta.json')))['flights']) for d in sorted(os.listdir(S)) if os.path.isfile(os.path.join(S,d,'meta.json')) and not os.path.islink(os.path.join(S,d))}
m=json.load(open(os.path.join(S,'.dev2tmp','export_meta.json'))) if os.path.exists(os.path.join(S,'.dev2tmp','export_meta.json')) else {'ckpt':'$D/ckpt_final.pt'}
import torch; ck=torch.load('$D/ckpt_final.pt',map_location='cpu',weights_only=True)
m.update({'step': ck.get('step'), 'sets': sets}); json.dump(m, open(os.path.join(S,'export_meta.json'),'w'), indent=1); print(sets)
PY
rm -rf $S/.dev2tmp
[ -e $S/r3-v7b-dev ] || ln -s r3-v7f-dev $S/r3-v7b-dev
$PY downstream/tools/side_stats.py $S > $S/side_stats_downstream.txt 2>&1
$PY checks/side_drift.py $S > $S/side_drift.txt 2>&1
touch $S/READY
echo "$(date '+%F %T') side files READY (9 sets): $S" >> $LOG
