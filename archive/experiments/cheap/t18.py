from vis import *
b=np.load('bias_true.npy'); E=np.load('E_r1.npy')
Wy=W[:,:,1]; e=np.zeros((N,K)); 
for k in range(1,K): e[:,k]=e[:,k-1]+0.2*(np.abs(Wy[:,k])/DT-e[:,k-1])
for thr in [0.0,0.3,0.45,0.55]:
    m=e>thr; m[:,0]=False
    est=np.array([-E[i,m[i],1].mean()/DT if m[i].sum()>10 else 0 for i in range(N)])
    estm=np.array([-np.median(E[i,m[i],1])/DT if m[i].sum()>10 else 0 for i in range(N)])
    print(thr,'frac %.2f'%m.mean(),'y rms err mean %.4f median %.4f corr %.2f'%(np.sqrt(((est-b[:,1])**2).mean()),np.sqrt(((estm-b[:,1])**2).mean()),np.corrcoef(est,b[:,1])[0,1]))
    for g,ss in GROUPS.items():
        mm=np.isin(sets,ss); print('    ',g,'%.4f'%np.sqrt(((est[mm]-b[mm,1])**2).mean()))
