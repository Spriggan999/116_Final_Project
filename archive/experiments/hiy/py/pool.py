# pool.py BIN_A BIN_B [groups] : paired stats per group and by true speed class (slow < 0.45 m/s RMS) from the hosteval cache
import sys, json, hashlib, numpy as np, os
from pathlib import Path
C=Path('/tmp/learned-94445/hosteval'); FE=Path('/tmp/learned-94445/feeds')
SP=json.load(open('/var/tmp/realism-94445/hiy/speeds.json'))
SETS={'dev':['s3-dev','s3-warehouse-dev','s3-forest-dev','agile-hard-dev','agile-xfast-dev','normal-dev'],
 'X':['normal-dev2']+sorted(s for s in os.listdir(FE) if s.startswith('rd-')),
 'Y':['train-hard','train-med','train-xfast','bias3-xfast','bias3-xxfast','hssd3'],
 'test':['s3-test','s3-warehouse-test','s3-forest-test','s4-warehouse','s4-forest','agile-hard-test','agile-xfast-test','fresh-hard','fresh-xfast','heldout','test2-hard','test2-xfast'],
 'slow':['normal-dev','normal-dev2'],
 'rt':['rt-forest-hard', 'rt-forest-Ldefault', 'rt-forest-Lextreme', 'rt-forest-Lfast', 'rt-forest-Lfaster', 'rt-forest-Lhard', 'rt-forest-Lnoisy', 'rt-forest-xfast', 'rt-room-hard', 'rt-room-Ldefault', 'rt-room-Lextreme', 'rt-room-Lfast', 'rt-room-Lfaster', 'rt-room-Lhard', 'rt-room-Lnoisy', 'rt-room-Lwindy', 'rt-room-xfast', 'rt-warehouse-hard', 'rt-warehouse-Ldefault', 'rt-warehouse-Lfast', 'rt-warehouse-Lfaster', 'rt-warehouse-Lhard', 'rt-warehouse-Lnoisy', 'rt-warehouse-Lwindy', 'rt-warehouse-xfast', 'euroc-mh'],
 'S':['normal-dev', 'normal-dev2', 'rd-forestig-Lnoisy', 'rd-forest-Ldefault', 'rd-forest-Lextreme', 'rd-forest-Lnoisy', 'rd-forest-Lwindy', 'rd-room-Ldefault', 'rd-room-Lextreme', 'rd-room-Lnoisy', 'rd-room-Lwindy', 'rd-warehouse-Ldefault', 'rd-warehouse-Lextreme', 'rd-warehouse-Lwindy', 'hssd3']}
h=lambda b: hashlib.sha1(Path(b).read_bytes()).hexdigest()[:16]
ha,hb=h(sys.argv[1]),h(sys.argv[2]); groups=sys.argv[3:] or ['dev','X','Y']
def get(hh,s,f):
    p=C/hh/(s+'__'+f+'.json'); return json.loads(p.read_text())['rmse'] if p.exists() else np.nan
def line(tag,x,y):
    d=y-x; n=len(d)
    if n<2: return
    lr=np.log(y/x)
    print('%-10s n=%3d A %.3f B %.3f diff %+.4f (se %.4f) better %3d/%3d logr %+.3f (se %.3f) maxworse %+.3f'%(tag,n,x.mean(),y.mean(),d.mean(),d.std(ddof=1)/np.sqrt(n),(d<0).sum(),n,lr.mean(),lr.std(ddof=1)/np.sqrt(n),d.max()))
A=[];B=[];S=[]
for g in groups:
    x=[];y=[];sp=[]
    for s in SETS[g]:
        for f in sorted(os.listdir(FE/s)): x.append(get(ha,s,f)); y.append(get(hb,s,f)); sp.append(SP.get(s+'__'+f,np.nan))
    x=np.array(x);y=np.array(y);sp=np.array(sp); ok=np.isfinite(x)&np.isfinite(y); x,y,sp=x[ok],y[ok],sp[ok]
    line(g,x,y); A+=list(x);B+=list(y);S+=list(sp)
A=np.array(A);B=np.array(B);S=np.array(S)
line('POOL',A,B)
for lo,hi,t in ((0,0.45,'slow<.45'),(0.45,0.7,'mid'),(0.7,9,'fast>.7')):
    m=(S>=lo)&(S<hi); line(t,A[m],B[m])
