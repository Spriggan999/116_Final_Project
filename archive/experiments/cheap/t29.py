from sim2 import *
D1=load('batch.npz'); D2=load('batch2.npz')
def feat(D):
    th=np.linalg.norm(D['A'],axis=-1); N,K=th.shape
    sm=np.zeros_like(th); sm[:,0]=th[:,0]
    for k in range(1,K): sm[:,k]=sm[:,k-1]+(DT/0.3)*(th[:,k]-sm[:,k-1])
    dev=np.abs(sm-9.81)   # thrust deviation
    return sm[:,20:].std(1), dev[:,20:].mean(1)
f1=feat(D1); f2=feat(D2)
print('s3: smoothed thrust std min %.3f mean %.3f ; mean|dev| min %.3f mean %.3f'%(f1[0].min(),f1[0].mean(),f1[1].min(),f1[1].mean()))
L=np.array([s.split('-')[-1] for s in D2['sets']])
for l in np.unique(L): m=L==l; print(l,'std min %.3f mean %.3f max %.3f | dev mean %.3f'%(f2[0][m].min(),f2[0][m].mean(),f2[0][m].max(),f2[1][m].mean()))
