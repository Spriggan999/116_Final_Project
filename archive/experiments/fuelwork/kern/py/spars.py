import sys, numpy as np
def load(fn):
    b=open(fn,'rb').read(); o=0; out=[]
    while o<len(b):
        n,nfr=np.frombuffer(b,np.int32,2,o); o+=8
        A=np.frombuffer(b,np.float64,n*n,o).reshape(n,n).copy(); o+=8*n*n
        L=np.tril(A); A=L+L.T-np.diag(np.diag(L)); out.append((nfr,A))
    return out
def symb(P):  # P bool sym; returns flops (sum over cols of (colcount)^2/2-ish = left-looking MAC count) and L pattern
    n=len(P); P=P.copy(); macs=0; Lp=np.zeros_like(P)
    for j in range(n):
        nz=np.nonzero(P[j+1:,j])[0]+j+1
        Lp[nz,j]=True; Lp[j,j]=True
        # elimination: fill among nz
        P[np.ix_(nz,nz)]=True
        macs+=len(nz)*(len(nz)+1)//2
    return macs,Lp
if __name__=='__main__':
    mats=load(sys.argv[1])
    print(len(mats),'matrices; n:',sorted(set(len(A) for _,A in mats)))
    for idx in [0,3,len(mats)//3,len(mats)//2,len(mats)-1]:
        nfr,A=mats[idx]; n=len(A); P=A!=0
        G0=8; nv=[8+9*k+6+c for k in range(nfr) for c in range(3)]
        full=n*(n+1)*(n+2)//6
        m0,_=symb(P)
        # v of frames >=2 first (chain), rest after
        vfirst=[i for i in nv if i>=8+9*2]
        rest=[i for i in range(n) if i not in vfirst]
        perm=vfirst+rest; m1,_=symb(P[np.ix_(perm,perm)])
        # nested: even frames' v first, then odd
        ve=[i for i in vfirst if ((i-8)//9)%2==0]; vo=[i for i in vfirst if ((i-8)//9)%2==1]
        perm2=ve+vo+rest; m2,_=symb(P[np.ix_(perm2,perm2)])
        # all v first (incl frames 0,1)
        perm3=nv+[i for i in range(n) if i not in nv]; m3,_=symb(P[np.ix_(perm3,perm3)])
        # density of blocks frame x frame for v rows
        zv = [(k, [int(np.any(A[8+9*k+6:8+9*k+9, 8+9*l:8+9*l+9]!=0)) for l in range(nfr)], int(np.any(A[8+9*k+6:8+9*k+9,:8]!=0))) for k in range(nfr)]
        print(f'#{idx} nfr {nfr} n {n} zero-frac {1-P.mean():.3f} dense {full} natural {m0} vfirst(k>=2) {m1} nested {m2} allv {m3}')
        for k,row,sh in zv: print('  v',k,''.join(map(str,row)),'sh',sh)
        # theta/p coupling frame x frame
        tp=[''.join(str(int(np.any(A[8+9*k:8+9*k+6,8+9*l:8+9*l+6]!=0))) for l in range(nfr)) for k in range(nfr)]
        print('  tp', ' '.join(tp))
