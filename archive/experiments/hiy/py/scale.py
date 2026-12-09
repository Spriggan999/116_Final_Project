# scale.py ESTDIR SET... : per-flight speed / excitation vs local scale errors (est/gt step lengths)
import sys, numpy as np
from pathlib import Path
F=Path('/tmp/learned-94445/feeds'); E=Path(sys.argv[1])
rows=[]
for s in sys.argv[2:]:
    for fd in sorted((F/s).iterdir()):
        p=E/(s+'__'+fd.name+'.npy')
        if not p.exists(): continue
        n=1200; e=np.load(p).astype(float)[:,:3]*1.0; g=np.fromfile(fd/'gt.f64').reshape(n,7)[:,:3]
        v=np.linalg.norm(np.diff(g,axis=0),axis=1)*20; spd=v.mean()
        # accel excitation: second difference of gt over 0.5 s (smoothed)
        L=10; gg=g[::L]; acc=np.linalg.norm(np.diff(gg,2,axis=0),axis=1)/(L/20)**2; ax=np.sqrt((acc**2).mean())
        ate=np.sqrt(((e-g)**2).sum(1).mean())
        # 2-s step lengths
        L=40; idx=np.arange(20,n-L,L); de=e[idx+L]-e[idx]; dg=g[idx+L]-g[idx]
        le=np.linalg.norm(de,axis=1); lg=np.linalg.norm(dg,axis=1); ok=lg>0.1
        r=le[ok]/lg[ok]; s_glob=(de*dg).sum()/(dg*dg).sum()
        # replace step lengths with true (keep direction) at 1 s, and scale-only fix
        L1=20; i1=np.arange(0,n-L1+1,L1); d1=np.diff(e[np.r_[i1,n-1]],axis=0); g1=np.diff(g[np.r_[i1,n-1]],axis=0)
        u=d1/np.maximum(np.linalg.norm(d1,axis=1,keepdims=True),1e-9); fix=np.vstack([e[:1],e[:1]+np.cumsum(u*np.linalg.norm(g1,axis=1,keepdims=True),0)])
        ate_len=np.sqrt(((fix-g[np.r_[i1,n-1]])**2).sum(1).mean())
        sbest=(e*g).sum()/(e*e).sum(); ate_sc=np.sqrt(((sbest*e-g)**2).sum(1).mean())
        rows.append((s,fd.name,spd,ax,ate,s_glob,np.std(np.log(r)) if ok.sum()>3 else np.nan,ate_len,ate_sc,sbest))
a=np.array([r[2:] for r in rows],float)
print('n',len(rows))
print('%-20s %5s %5s %6s %6s %6s %6s %6s %6s'%('flight','spd','acc','ate','sglob','sdlogr','ateLen','ateSc','sbest'))
for r in rows: print('%-20s %5.2f %5.2f %6.3f %6.3f %6.3f %6.3f %6.3f %6.3f'%(((r[0][:8]+r[1][-12:]),)+tuple(r[2:])))
for lo,hi in ((0,0.45),(0.45,0.7),(0.7,9)):
    m=(a[:,0]>=lo)&(a[:,0]<hi)
    if m.sum(): print('speed %.2f-%.2f n=%d: ate %.3f sglob %.3f sd(log steplen ratio 2s) %.3f ateLen %.3f ateScale %.3f acc %.2f'%(lo,hi,m.sum(),a[m,2].mean(),a[m,3].mean(),np.nanmean(a[m,4]),a[m,5].mean(),a[m,6].mean(),a[m,1].mean()))
print('corr(sglob, spd) %.2f corr(sglob, acc) %.2f corr(sdlogr, acc) %.2f corr(ate,spd) %.2f'%(np.corrcoef(a[:,3],a[:,0])[0,1],np.corrcoef(a[:,3],a[:,1])[0,1],np.corrcoef(np.nan_to_num(a[:,4]),a[:,1])[0,1],np.corrcoef(a[:,2],a[:,0])[0,1]))
