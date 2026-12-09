"""reps.py: count exactly-repeated consecutive frames per flight (sim dev sets) -> reps.json"""
import numpy as np, json
from pathlib import Path
F = Path('/tmp/learned-94445/feeds'); out = {}
for s in ['s3-dev','s3-warehouse-dev','s3-warehouse-dev2','s3-forest-dev','s3-forest-dev2','train-hard','train-med','yaw-dev','r3-v7f-dev','r3-v8f-dev']:
    for f in sorted((F/s).iterdir()):
        n,h,w = map(int,(f/'shape.txt').read_text().split()[:3])
        a = np.memmap(f/'frames.g8', np.uint8, 'r', shape=(n,h,w))
        r = [i for i in range(1,n) if np.array_equal(a[i], a[i-1])]
        out[f'{s}__{f.name}'] = dict(n=len(r), first=r[:5])
json.dump(out, open('/var/tmp/realism-94445/g2route/reps.json','w'))
for s in sorted(set(k.split('__')[0] for k in out)):
    v=[out[k]['n'] for k in out if k.startswith(s+'__')]; print(s, len(v), 'with reps', sum(x>0 for x in v), 'counts', [x for x in v if x])
