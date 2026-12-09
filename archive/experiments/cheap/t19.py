from vis import *
E=np.zeros((N,K,3))
for i in range(N):
    r=np.load(f'out_g1/{sets[i]}__{names[i]}.npy'); E[i,1:1+len(r)]=r[:,3:6]
m=E[:,1:].mean(1)/DT
for g,ss in GROUPS.items():
    mm=np.isin(sets,ss); print(g,'vision rot error with GT rot, per-flight mean rms (x,y,z):',np.sqrt((m[mm]**2).mean(0)).round(4))
