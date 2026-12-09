from common import *
D=s3(); P=D['P']; N,K=P.shape[:2]; R=qmat(D['Q']); H=np.load(CH+'sat12.npz')['H1'].astype(bool)
V=targets(D); u=np.einsum('nkji,j->nki',R,np.array([0,1.,0]))
sp=np.hypot(V[...,0],V[...,2]); tl=np.hypot(u[...,0],u[...,2])
print('hit frac',H.mean())
for nm,m in [('hit',H),('nohit',~H)]:
    print(nm,'speed mean %.3f p50 %.3f p90 %.3f'%(sp[m].mean(),np.median(sp[m]),np.percentile(sp[m],90)),'tilt mean %.3f p90 %.3f'%(tl[m].mean(),np.percentile(tl[m],90)))
# sustained hits: run length
h=np.zeros((N,K)); c=np.zeros(N)
for k in range(K): c=np.where(H[:,k],c+1,0); h[:,k]=c
for L in [3,6,10,20]:
    m=h>=L; print('run>=%d frac %.3f speed mean %.3f p90 %.3f tilt mean %.3f p90 %.3f'%(L,m.mean(),sp[m].mean(),np.percentile(sp[m],90),tl[m].mean(),np.percentile(tl[m],90)))
# gaps between sustained-hit runs (L>=6)
m=h>=6; gaps=[]
for i in range(N):
    idx=np.where(m[i])[0]
    if len(idx)>1: g=np.diff(idx); gaps+=list(g[g>1]*DT)
print('gap s p50 %.1f p90 %.1f max %.1f'%(np.median(gaps),np.percentile(gaps,90),max(gaps)), 'flights with runs',(m.sum(1)>0).sum())
