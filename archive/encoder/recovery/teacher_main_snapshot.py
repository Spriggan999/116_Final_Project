"""Freeze a MAIN snapshot only after an independent scene-family/trajectory audit."""
import json,hashlib,sys,time
from pathlib import Path
from collections import defaultdict
E=Path('/var/tmp/realism-94445/enc')
D=E/'data'
OUT=E/'recovery/main-teacher-v1.json'
PROOF=E/'recovery/main-teacher-v1-audit.json'

def audit(index):
    groups=defaultdict(set)
    counts=defaultdict(int)
    for e in index['entries']:
        src,scene,split=e['source'],e['scene'],e['split']
        counts[(e['domain'],split)]+=1
        key=('trajectory',src,scene,e['flight'])
        groups[key].add(split)
        if src=='hssd':groups[('hssd-family',scene.split('_')[0])].add(split)
        elif not src.startswith('ta_'):groups[('scene',src,scene)].add(split)
    conflicts={str(k):sorted(v) for k,v in groups.items() if len(v)>1}
    assert not conflicts,conflicts
    assert all(counts[(domain,split)] for domain in ('room','warehouse','forest') for split in ('train','val'))
    return {f'{d}/{s}':n for (d,s),n in counts.items()}

if OUT.exists() and PROOF.exists():
    raw=OUT.read_bytes()
    proof=json.loads(PROOF.read_text())
    assert hashlib.sha256(raw).hexdigest()==proof['index_sha256']
    audit(json.loads(raw))
    print('Existing independently audited immutable teacher snapshot verified',flush=True)
else:
    marker=json.loads((D/'MAIN_READY.json').read_text())
    assert marker['ready'] and marker['errors']==[]
    raw=(D/'index/main.json').read_bytes()
    index=json.loads(raw)
    assert len(index['entries'])==marker['clips'],'index/marker changed during read; retry'
    counts=audit(index)
    proof={'timestamp':time.strftime('%F %T'),'publisher_timestamp':marker['timestamp'],
           'index_sha256':hashlib.sha256(raw).hexdigest(),'clips':len(index['entries']),
           'scene_family_conflicts':[],'counts':counts,'scope':'Metadata only; no test examples decoded'}
    with OUT.open('xb') as f:f.write(raw)
    PROOF.write_text(json.dumps(proof,indent=1))
    print('Frozen independently audited teacher snapshot',json.dumps(proof),flush=True)
