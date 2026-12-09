# pair.py BIN_A BIN_B sets... : paired per-flight compare from hosteval cache (run hosteval first)
import sys, json, hashlib, numpy as np, os
from pathlib import Path
ROOT=Path('/tmp/learned-94445'); C=ROOT/'hosteval'; FE=ROOT/'feeds'
G={'dev':['s3-dev','s3-warehouse-dev','s3-forest-dev','agile-hard-dev','agile-xfast-dev','normal-dev'],
   'test':['s3-test','s3-warehouse-test','s3-forest-test','s4-warehouse','s4-forest','agile-hard-test','agile-xfast-test','fresh-hard','fresh-xfast','heldout','test2-hard','test2-xfast']}
def h(b): return hashlib.sha1(Path(b).read_bytes()).hexdigest()[:16]
a,b=sys.argv[1],sys.argv[2]; sets=[s for x in sys.argv[3:] for s in G.get(x,[x])]
ha,hb=h(a),h(b)
def get(hh,s,f):
    p=C/hh/(s+'__'+f+'.json'); return json.loads(p.read_text())['rmse'] if p.exists() else np.nan
rows=[]
for s in sets:
    for f in sorted(os.listdir(FE/s)): rows.append((s,f,get(ha,s,f),get(hb,s,f)))
def summ(name,R):
    x=np.array([r[2] for r in R]); y=np.array([r[3] for r in R]); ok=np.isfinite(x)&np.isfinite(y); x,y=x[ok],y[ok]; d=y-x; n=len(d)
    if n==0: return
    lr=np.log(y/x)
    print('%-18s n=%3d A %.3f B %.3f diff %+.4f (se %.4f) better %d worse %d same %d  logr %+.3f (se %.3f)'%(name,n,x.mean(),y.mean(),d.mean(),d.std(ddof=1)/np.sqrt(n) if n>1 else 0,(d<-1e-4).sum(),(d>1e-4).sum(),(abs(d)<=1e-4).sum(),lr.mean(),lr.std(ddof=1)/np.sqrt(n) if n>1 else 0))
for s in sets: summ(s,[r for r in rows if r[0]==s])
summ('ALL',rows)
if '-v' in os.environ.get('PV',''):
    for r in rows: print('%-18s %-32s %.3f %.3f %+.3f'%r[:2]+(r[2],r[3],r[3]-r[2]) if False else '%-18s %-32s %.3f %.3f %+.3f'%(r[0],r[1],r[2],r[3],r[3]-r[2]))
