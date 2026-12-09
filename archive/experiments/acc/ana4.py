import numpy as np, sys
sys.argv=[sys.argv[0]]
exec(open('ana3.py').read().split("for th in")[0])
def shr(e,lo,hi,s0=2.5):
    s,sii,svi,svv=e; r2=svi*svi/max(sii*svv,1e-9) if svi>0 else 0
    w=np.clip((r2-lo)/(hi-lo),0,1); return np.exp(w*np.log(s)+(1-w)*np.log(s0))
for th,W0 in [(0.3,1.0),(0.2,1.0),(0.4,1.0)]:
  for lo,hi in [(0,1e-9),(0.1,0.3),(0.15,0.4),(0.2,0.5),(0.05,0.25)]:
    line=f'th {th} W0 {W0} r2 {lo}-{hi}: '
    for g,L in res.items():
        r=np.array([np.log(shr(est(a,th,W0),lo,hi)/k) for k,a in L])
        line+=f'{g} {np.exp(np.median(r)):4.2f}/{np.mean(np.abs(r)):4.2f}  '
    print(line,flush=True)
