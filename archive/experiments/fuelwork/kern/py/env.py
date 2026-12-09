import sys, numpy as np
sys.path.insert(0,'/var/tmp/realism-94445/fuelwork/kern/py')
from spars import load, symb
def env_cost(P):
    n=len(P); s=np.array([np.nonzero(P[i,:i+1])[0][0] for i in range(n)])
    c=0
    for i in range(n):
        for j in range(s[i],i+1):
            c+=j-max(s[i],s[j])
    return c
mats=load(sys.argv[1])
tot={}
for nfr,A in mats:
    n=len(A); P=A!=0
    if nfr<11: continue
    TP=lambda k: list(range(8+9*k,8+9*k+6)); V=lambda k: list(range(8+9*k+6,8+9*k+9)); SH=list(range(8))
    orders={
     'natural': list(range(n)),
     'vA_tp_v01_sh': sum([V(k) for k in range(2,nfr)],[])+sum([TP(k) for k in range(nfr)],[])+V(0)+V(1)+SH,
     'vD_tp_v01_sh': sum([V(k) for k in range(nfr-1,1,-1)],[])+sum([TP(k) for k in range(nfr)],[])+V(0)+V(1)+SH,
     'vD_tpD_v01_sh': sum([V(k) for k in range(nfr-1,1,-1)],[])+sum([TP(k) for k in range(nfr-1,-1,-1)],[])+V(0)+V(1)+SH,
     'vA_tpD_v01_sh': sum([V(k) for k in range(2,nfr)],[])+sum([TP(k) for k in range(nfr-1,-1,-1)],[])+V(0)+V(1)+SH,
     'fw_D': sum([V(k)+TP(k) for k in range(nfr-1,1,-1)],[])+TP(1)+TP(0)+V(0)+V(1)+SH,
     'fw_D2': sum([TP(k)+V(k) for k in range(nfr-1,1,-1)],[])+TP(1)+TP(0)+V(0)+V(1)+SH,
     'vD_tpD_v1_tp_v0_sh': sum([V(k) for k in range(nfr-1,1,-1)],[])+sum([TP(k) for k in range(nfr-1,-1,-1)],[])+V(1)+V(0)+SH,
     'vA_v01tp_sh': sum([V(k) for k in range(2,nfr)],[])+V(1)+V(0)+sum([TP(k) for k in range(nfr)],[])+SH,
    }
    for name,o in orders.items():
        Q=P[np.ix_(o,o)]
        e=env_cost(Q); m,_=symb(Q)
        sv=np.array([np.nonzero(Q[i,:i+1])[0][0] for i in range(n)]); pr=int(np.sum(np.arange(n)-sv+1))
        a=tot.setdefault(name,[0,0,0,0]); a[0]+=e; a[1]+=m; a[2]+=1; a[3]+=pr
for k,(e,m,c,pr) in tot.items(): print(f'{k:20s} envelope {e/c:9.0f} sparse {m/c:9.0f} pairs {pr/c:7.0f}')
