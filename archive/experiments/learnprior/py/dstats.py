"""speed / path-length distribution per split and scene kind (from caches)"""
import numpy as np, sys
L='/var/tmp/realism-94445/learnprior/cache/'
for sp in sys.argv[1:]:
    d=np.load(L+sp+'.npz'); v=d['vw']; sp_=np.linalg.norm(v,axis=2); dt=0.05
    rms=np.sqrt((sp_**2).mean(1)); mpm=sp_.sum(1)*dt/ (sp_.shape[1]*dt/60); hov=(sp_<0.1).mean(1)
    # angle between horizontal velocity and nose (yaw)
    ang=np.abs(np.angle(np.exp(1j*(np.arctan2(v[...,1],v[...,0])-d['yaw']))))
    mv=sp_>0.3; amed=np.array([np.median(a[m]) if m.sum()>20 else np.nan for a,m in zip(ang,mv)])
    print(f'== {sp}: {len(rms)} flights, {len(set(["-".join(n.split("-")[:-3]) for n in d["names"]]))} scenes')
    for k in sorted(set(d['kinds'])):
        m=d['kinds']==k
        q=lambda x: f'{np.median(x):5.2f} [{np.percentile(x,10):5.2f},{np.percentile(x,90):5.2f}]'
        print(f'  {k:9s} n={m.sum():4d} rms {q(rms[m])} m/s  m/min {q(mpm[m])}  hover% {100*hov[m].mean():4.1f}  |v-nose| med deg {np.degrees(np.nanmedian(amed[m])):5.1f}')
    q=lambda x: f'{np.median(x):5.2f} [{np.percentile(x,10):5.2f},{np.percentile(x,90):5.2f}]'
    print(f'  ALL       rms {q(rms)}  m/min {q(mpm)}  frac rms in [0.8,1.5]: {((rms>=.8)&(rms<=1.5)).mean():.2f}  m/min in [40,140]: {((mpm>=40)&(mpm<=140)).mean():.2f}')
