import sys, numpy as np
sys.path.insert(0,'/var/tmp/realism-94445/fuelwork/kern/py')
from spars import load
from sim import segs_for, profile
CM,CR,CG,CC=3.307,5.29,210.6,349.5
def cost(sg, G=0, rnd=4, gmax=8):
    seg_of=[]
    for c,(p,l,f) in enumerate(sg): seg_of+=[c]*l
    n=len(seg_of); tot=0; ng=0
    for j in range(n):
        c=seg_of[j]; pc,lc,fc=sg[c]
        runs=[]; cur=[]; gap=[]
        for b in range(c,len(sg)):
            p2,l2,f2=sg[b]; lo=max(p2,j+1); hi=p2+l2
            if lo>=hi: continue
            if f2<=j:
                if gap:
                    ks=min(cur) if cur else j
                    q=-(-(j-ks)//rnd)
                    if cur and len(gap)*q*rnd<=G: cur+=gap
                    elif cur: runs.append(cur); cur=[]
                    gap=[]
                cur+=[max(f2,fc)]*(hi-lo)
            else:
                if cur: gap+=[10**9]*(hi-lo)
        if cur: runs.append(cur)
        mac=-(-(j-fc)//rnd)*rnd; grp=0; rows=0
        for run in runs:
            i=0; R=len(run); rows+=R
            while i<R:
                g=next(x for x in (16,8,4,2,1) if x<=gmax and R-i>=x)
                ks=min(min(run[i:i+g]),j); q=-(-(j-ks)//rnd); mac+=q*rnd*g; grp+=1; i+=g
        tot+=CM*mac+CR*rows+CG*grp+CC; ng+=grp
    return tot, ng
if __name__=='__main__':
    mats=[m for f in sys.argv[1:] for m in load(f) if m[0]==11][::5]
    for G in [0,8,16,32,64]:
        v=[cost(profile(A,segs_for('zz',nfr)),G=G) for nfr,A in mats]
        print('zz G',G,f'mean {np.mean([a for a,b in v]):9.0f} max {np.max([a for a,b in v]):9.0f} groups {np.mean([b for a,b in v]):.0f}')
