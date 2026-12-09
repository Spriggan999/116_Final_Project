# pool.py BIN_A BIN_B : pooled paired stats over dev92 + X112 + Y87 (from hosteval cache)
import sys, json, hashlib, numpy as np, os
from pathlib import Path
C=Path('/tmp/learned-94445/hosteval'); FE=Path('/tmp/learned-94445/feeds')
SETS={'dev':['s3-dev','s3-warehouse-dev','s3-forest-dev','agile-hard-dev','agile-xfast-dev','normal-dev'],
 'X':['normal-dev2']+sorted(s for s in os.listdir(FE) if s.startswith('rd-')),
 'Y':['train-hard','train-med','train-xfast','bias3-xfast','bias3-xxfast','hssd3'],
 'test':['s3-test','s3-warehouse-test','s3-forest-test','s4-warehouse','s4-forest','agile-hard-test','agile-xfast-test','fresh-hard','fresh-xfast','heldout','test2-hard','test2-xfast'],
 'bigscene':['s3-test','s3-warehouse-test','s3-forest-test','s4-warehouse','s4-forest','agile-hard-test','agile-xfast-test','fresh-hard','fresh-xfast','heldout','test2-hard','test2-xfast']}
h=lambda b: hashlib.sha1(Path(b).read_bytes()).hexdigest()[:16]
ha,hb=h(sys.argv[1]),h(sys.argv[2]); groups=sys.argv[3:] or ['dev','X','Y']
def get(hh,s,f):
    p=C/hh/(s+'__'+f+'.json'); return json.loads(p.read_text())['rmse'] if p.exists() else np.nan
allx=[];ally=[]
for g in groups:
    x=[];y=[]
    for s in SETS[g]:
        for f in sorted(os.listdir(FE/s)): x.append(get(ha,s,f)); y.append(get(hb,s,f))
    x=np.array(x);y=np.array(y); ok=np.isfinite(x)&np.isfinite(y); x,y=x[ok],y[ok]; allx+=list(x); ally+=list(y)
    d=y-x; lr=np.log(y/x); n=len(d)
    print('%-6s n=%3d A %.3f B %.3f diff %+.4f (se %.4f) better %d/%d  logr %+.3f (se %.3f)  med-diff %+.4f'%(g,n,x.mean(),y.mean(),d.mean(),d.std(ddof=1)/np.sqrt(n),(d<0).sum(),n,lr.mean(),lr.std(ddof=1)/np.sqrt(n),np.median(d)))
x=np.array(allx);y=np.array(ally);d=y-x;lr=np.log(y/x);n=len(d)
print('%-6s n=%3d A %.3f B %.3f diff %+.4f (se %.4f) better %d/%d  logr %+.3f (se %.3f)  med-diff %+.4f'%('POOL',n,x.mean(),y.mean(),d.mean(),d.std(ddof=1)/np.sqrt(n),(d<0).sum(),n,lr.mean(),lr.std(ddof=1)/np.sqrt(n),np.median(d)))
