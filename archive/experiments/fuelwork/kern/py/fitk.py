import sys, json, numpy as np
sys.path.insert(0,'/var/tmp/realism-94445/fuelwork/kern/py')
from spars import load
import sim
tag=sys.argv[1]
C=[];XT=[];YT=[];SB=[];SS=[]
for i in range(1,6):
    mats=load(f'/dev/shm/kern_hs{i}.bin'); cols=np.load(f'/dev/shm/kern_hs{i}_{tag}_cols.npy'); rows=json.load(open(f'/dev/shm/kern_hs{i}_{tag}.json'))
    C.append(cols); k=0
    for (nfr,A),r in zip(mats,rows):
        n=len(A); c=cols[k:k+n]; k+=n
        sg=sim.profile(A, sim.segs_for('zz',nfr))
        E2=sum(l*((p+(l-1)/2.0)-f)**2 for p,l,f in sg); E1=sum(l*((p+(l-1)/2.0)-f) for p,l,f in sg)
        XT.append([E2,E1,n,1]); YT.append(c[:,2].sum()); SB.append((n,r['skb'])); SS.append((n,r['sks'],r['solve']))
c=np.concatenate(C)
X=np.c_[c[:,4],c[:,5],c[:,6],np.ones(len(c))]; y=c[:,2]
w,*_=np.linalg.lstsq(X,y,rcond=None); r=y-X@w; print('col fit mac rows grp const',np.round(w,3),'resid sd %.0f'%r.std())
XT=np.array(XT,float); YT=np.array(YT); w,*_=np.linalg.lstsq(XT,YT,rcond=None); r=YT-XT@w
print('total fit E2 E1 n 1',np.round(w,4),'resid sd %.0f max %.0f (mean %.0f)'%(r.std(),np.abs(r).max(),YT.mean()))
SB=np.array(SB,float); SS=np.array(SS,float)
for nm,a,b in [('build',SB[:,0],SB[:,1]),('sksolve',SS[:,0],SS[:,1]),('densesolve',SS[:,0],SS[:,2])]:
    w,*_=np.linalg.lstsq(np.c_[a*a,np.ones(len(a))],b,rcond=None); print(nm,'per n^2 %.3f const %.0f'%tuple(w), 'at n=107: %.0f'%(w[0]*107*107+w[1]))
