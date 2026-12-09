import numpy as np, json, os
from pathlib import Path
F=Path('/tmp/learned-94445/feeds'); out={}
for s in sorted(x for x in os.listdir(F) if (F/x).is_dir()):
    for fd in sorted((F/s).iterdir()):
        if not (fd/'gt.f64').exists(): continue
        g=np.fromfile(fd/'gt.f64'); n=g.size//7; g=g.reshape(n,7)[:,:3]
        v=np.linalg.norm(np.diff(g,axis=0),axis=1)*20
        out[s+'__'+fd.name]=float(np.sqrt((v**2).mean()))
json.dump(out,open('/var/tmp/realism-94445/hiy/speeds.json','w'))
import collections; d=collections.defaultdict(list)
for k,v in out.items(): d[k.split('__')[0]].append(v)
for s,v in d.items(): print('%-22s n=%3d rms speed mean %.2f min %.2f max %.2f'%(s,len(v),np.mean(v),min(v),max(v)))
