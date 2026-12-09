from feat import *
from t25 import runx
F=dict(np.load('feat.npz')); ref=ate(const()); Wy=W[:,:,1]-B*DT
prior=0.8*np.clip(1-F['e025']/1.0,0,1)
sc=fw.mean(1)/prior.mean(1)
print('per-flight scale stats', {g:(sc[np.isin(sets,ss)].mean().round(2),sc[np.isin(sets,ss)].std().round(2)) for g,ss in GROUPS.items()})
report(ate(runx(Wy,speed=prior*sc[:,None]*np.exp(-0.5*(0.005*t)**2))),'oracle per-flight scale',ref)
report(ate(runx(Wy,speed=prior*sc[:,None]*np.exp(-0.5*(0.005*t)**2),lam=0)),'oracle per-flight scale lam0',ref)
report(ate(runx(Wy,speed=np.full((N,K),1.0)*fw.mean(1)[:,None],lam=0)),'oracle const mean fwd speed lam0',ref)
