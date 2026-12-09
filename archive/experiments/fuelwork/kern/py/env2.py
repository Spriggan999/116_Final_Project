import sys, numpy as np
sys.path.insert(0,'.')
from spars import load
from env import env_cost
res={}
for fn in sys.argv[1:]:
    for nfr,A in load(fn):
        n=len(A); P=A!=0
        if nfr<11: continue
        TP=lambda k: list(range(8+9*k,8+9*k+6)); V=lambda k: list(range(8+9*k+6,8+9*k+9)); SH=list(range(8))
        Pd=P.copy()
        for k in range(nfr):
            for l in range(nfr): Pd[np.ix_(TP(k),TP(l))]=True
        Pd[np.ix_(V(0),range(n))]=True; Pd[np.ix_(range(n),V(0))]=True
        orders={'natural':list(range(n)),
         'fw_D': sum([V(k)+TP(k) for k in range(nfr-1,1,-1)],[])+TP(1)+TP(0)+V(0)+V(1)+SH,
         'fw_D1': sum([V(k)+TP(k) for k in range(nfr-1,0,-1)],[])+TP(0)+V(0)+SH,
         'fw_D1b': sum([V(k)+TP(k) for k in range(nfr-1,0,-1)],[])+V(0)+TP(0)+SH,
         'fw_A': sum([V(k)+TP(k) for k in range(2,nfr)],[])+TP(1)+TP(0)+V(0)+V(1)+SH,
        }
        for name,o in orders.items():
            for tag,PP in (('',P),('_dense',Pd)):
                e=env_cost(PP[np.ix_(o,o)])
                r=res.setdefault(name+tag,[]); r.append(e)
for k,v in res.items(): v=np.array(v); print(f'{k:18s} mean {v.mean():8.0f} max {v.max():8.0f} min {v.min():8.0f} n {len(v)}')
