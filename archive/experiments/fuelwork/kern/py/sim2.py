import sys, numpy as np
sys.path.insert(0,'/var/tmp/realism-94445/fuelwork/kern/py')
from spars import load
from sim import segs_for, profile, groups
def cost(sg, CM=3.4, CG=173, CC=335, pair=False, rnd=8):
    seg_of=[]; 
    for c,(p,l,f) in enumerate(sg): seg_of+= [c]*l
    n=len(seg_of); tot=0; js=list(range(n))
    j=0
    while j<n:
        c=seg_of[j]; pc,lc,fc=sg[c]
        two = pair and j+1<pc+lc
        # rows below (j+1 if two), eligible segments per j: use j (eligible for j+1 superset handled as j's set)
        start=j+2 if two else j+1
        runs=[]; cur=[]
        for b in range(c,len(sg)):
            p2,l2,f2=sg[b]
            lo=max(p2,start); hi=p2+l2
            if lo>=hi: continue
            if f2<=j: cur.append((lo,hi,max(f2,fc)))
            else:
                if cur: runs.append(cur); cur=[]
        if cur: runs.append(cur)
        mac=0; grp=0
        for run in runs:
            rows=[]
            for lo,hi,f in run: rows+=[f]*(hi-lo)
            i=0; R=len(rows)
            while i<R:
                g=8 if R-i>=8 else (4 if R-i>=4 else (2 if R-i>=2 else 1))
                ks=min(rows[i:i+g]); m=-(-(j-ks)//rnd)*rnd
                mac+=m*g*(2 if two else 1); grp+=1; i+=g
        mac+= (j-fc+3.5)*(2 if two else 1)
        tot+=CM*mac+CG*grp+CC*(2 if two else 1)
        j+=2 if two else 1
    return tot
if __name__=='__main__':
    mats=[m for f in sys.argv[1:] for m in load(f) if m[0]==11][::4]
    for order in ['fw_D','zz']:
        for pair in [False,True]:
            for rnd in [8,4]:
                v=[cost(profile(A,segs_for(order,nfr)),pair=pair,rnd=rnd) for nfr,A in mats]
                print(order,pair,rnd,f'mean {np.mean(v):9.0f} max {np.max(v):9.0f}')
