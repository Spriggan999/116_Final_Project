from vis import *
b=np.load('bias_true.npy')
E=np.zeros((N,K,3))
for i in range(N):
    r=np.load(f'out_r1/{sets[i]}__{names[i]}.npy'); E[i,1:1+len(r)]=r[:,3:6]
est=-E[:,1:].mean(1)/DT
for ax in range(3):
    print('axis',ax,'corr %.2f'%np.corrcoef(est[:,ax],b[:,ax])[0,1],'rms err %.4f'%np.sqrt(((est[:,ax]-b[:,ax])**2).mean()),'rms bias %.4f'%np.sqrt((b[:,ax]**2).mean()))
# robust: median
estm=-np.median(E[:,1:],axis=1)/DT
print('median y: rms err %.4f'%np.sqrt(((estm[:,1]-b[:,1])**2).mean()))
for g,ss in GROUPS.items():
    m=np.isin(sets,ss); print(g,'y rms err %.4f'%np.sqrt(((est[m,1]-b[m,1])**2).mean()))
np.save('E_r1.npy',E)
