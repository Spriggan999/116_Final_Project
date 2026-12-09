from load import *
C=np.array([-0.0485,-0.0105,0.2835])
fl=flights()
import collections
agg=collections.defaultdict(list)
for f in fl:
    p=f['gt'][:,:3]
    r0=np.sqrt((p**2).sum(1).mean()); rc=np.sqrt(((p-C)**2).sum(1).mean()); rm=np.sqrt(((p-p.mean(0))**2).sum(1).mean())
    v=np.diff(p,axis=0)/0.05; sp=np.linalg.norm(v,axis=1)
    agg[f['set']].append((r0,rc,rm,sp.mean(),np.abs(p).max(),f['cfg']['fx'], *p.mean(0)))
for s,a in agg.items():
    a=np.array(a); print(f"{s:20s} n={len(a)} origin {a[:,0].mean():.2f} const {a[:,1].mean():.2f} (max {a[:,1].max():.2f}) oracle-mean {a[:,2].mean():.2f} speed {a[:,3].mean():.2f} maxabs {a[:,4].mean():.1f} fx {a[:,5].min():.0f}-{a[:,5].max():.0f} meanpos {a[:,6:].mean(0).round(2)}")
