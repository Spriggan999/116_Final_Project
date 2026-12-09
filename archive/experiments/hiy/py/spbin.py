# spbin.py ESTDIR SET... : 1-s est/true step length binned by true 1-s speed and by true accel (slow flights)
import sys, numpy as np, json
from pathlib import Path
F=Path('/tmp/learned-94445/feeds'); E=Path(sys.argv[1]); SP=json.load(open('/var/tmp/realism-94445/hiy/speeds.json'))
T=[];S=[];A=[]
for s in sys.argv[2:]:
    for fd in sorted((F/s).iterdir()):
        p=E/(s+'__'+fd.name+'.npy')
        if not p.exists() or SP[s+'__'+fd.name]>=0.45: continue
        e=np.load(p).astype(float)[:,:3]; g=np.fromfile(fd/'gt.f64').reshape(1200,7)[:,:3]
        L=20; idx=np.arange(40,1200-L-L,L)
        de=np.linalg.norm(e[idx+L]-e[idx],axis=1); dg=np.linalg.norm(g[idx+L]-g[idx],axis=1)
        vg1=(g[idx+L]-g[idx]); vg0=(g[idx]-g[idx-L]); acc=np.linalg.norm(vg1-vg0,axis=1)  # m/s^2 over 1 s
        T+=list(dg);S+=list(de);A+=list(acc)
T=np.array(T);S=np.array(S);A=np.array(A)
print('true 1-s step (m) bins: n, mean true, mean est, ratio of sums, sd log ratio')
for lo,hi in ((0,.1),(.1,.2),(.2,.3),(.3,.4),(.4,.6),(.6,2)):
    m=(T>=lo)&(T<hi); 
    if m.sum()>5: print('  %.1f-%.1f n=%4d true %.3f est %.3f ratio %.3f sdlog %.3f'%(lo,hi,m.sum(),T[m].mean(),S[m].mean(),S[m].sum()/T[m].sum(),np.std(np.log(np.maximum(S[m],1e-3)/T[m]))))
print('accel bins (|dv| over 1 s):')
for lo,hi in ((0,.05),(.05,.1),(.1,.2),(.2,.4),(.4,5)):
    m=(A>=lo)&(A<hi)&(T>0.1)
    if m.sum()>5: print('  %.2f-%.2f n=%4d ratio %.3f sdlog %.3f'%(lo,hi,m.sum(),S[m].sum()/T[m].sum(),np.std(np.log(np.maximum(S[m],1e-3)/T[m]))))
