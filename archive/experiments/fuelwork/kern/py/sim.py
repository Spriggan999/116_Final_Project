import sys, numpy as np
sys.path.insert(0,'/var/tmp/realism-94445/fuelwork/kern/py')
from spars import load
CM, CG, CC = 3.4, 173, 335
def segs_for(order, nfr):
    TP=lambda k:(8+9*k,6); V=lambda k:(8+9*k+6,3); SH=(0,8)
    if order=='fw_D': L=sum([[V(k),TP(k)] for k in range(nfr-1,0,-1)],[])+[TP(0),V(0),SH]
    if order=='vD_tpD': L=[V(k) for k in range(nfr-1,0,-1)]+[TP(k) for k in range(nfr-1,-1,-1)]+[V(0),SH]
    if order=='vD_tpD2': L=[V(k) for k in range(nfr-1,0,-1)]+[TP(k) for k in range(nfr-1,0,-1)]+[TP(0),V(0),SH]
    if order=='zz':
        L=[]; ks=list(range(nfr-1,0,-1)); flip=False
        for k in ks:
            L+= [TP(k),V(k)] if flip else [V(k),TP(k)]; flip=not flip
        L+=[TP(0),V(0),SH]
    return L
def profile(A, segs):
    perm=sum([list(range(o,o+l)) for o,l in segs],[]); P=(A!=0)[np.ix_(perm,perm)]
    p=0; out=[]
    for o,l in segs:
        f=min(np.nonzero(P[i,:i+1])[0][0] for i in range(p,p+l)); out.append((p,l,f)); p+=l
    return out
def groups(nr):
    g=nr//8; nr%=8; g+= (nr>=4)+((nr%4)>=2)+(nr%2); return g
def cost(sg, n, G):
    tot=0
    for c,(pc,lc,fc) in enumerate(sg):
        for j in range(pc,pc+lc):
            m=(j-fc+7)//8; mac=8*m; grp=0
            # runs
            runs=[]  # list of (rows, ks)
            cur_rows=pc+lc-1-j; ks=fc; b=c+1; pending_gap=0
            while b<len(sg):
                p2,l2,f2=sg[b]
                if f2<=j:
                    if pending_gap:
                        mm=(j-min(ks,max(f2,fc))+7)//8
                        if cur_rows>0 and pending_gap*mm<=G: cur_rows+=pending_gap
                        else:
                            if cur_rows>0: runs.append((cur_rows,ks))
                            cur_rows=0; ks=10**9
                        pending_gap=0
                    cur_rows+=l2; ks=min(ks,max(f2,fc))
                else: pending_gap+=l2
                b+=1
            if cur_rows>0: runs.append((cur_rows,ks))
            for r,k in runs:
                mm=(j-k+7)//8; mac+=8*mm*r; grp+=groups(r)
            tot+=CM*mac+CG*grp+CC
    return tot
if __name__=='__main__':
  mats=[m for f in sys.argv[1:] for m in load(f) if m[0]==11]
  res={}
  for nfr,A in mats[::3]:
      for order in ['fw_D','vD_tpD','vD_tpD2']:
          sg=profile(A, segs_for(order,nfr))
          for G in [0,8,16,32,1000]:
              res.setdefault((order,G),[]).append(cost(sg,len(A),G))
  for k,v in res.items(): print(k, f'mean {np.mean(v):9.0f} max {np.max(v):9.0f}')
