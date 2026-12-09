import numpy as np, glob, os, json
from load import Rci
from bsat import sat_bias
FE='/tmp/learned-94445/feeds'
rows=[]
sets=[s for s in sorted(os.listdir(FE)) if s.startswith(('rd-','rt-','s3-'))]
for s in sets:
    for d in sorted(glob.glob(f'{FE}/{s}/*')):
        if not os.path.exists(d+'/imu.f64'): continue
        sh=open(d+'/shape.txt').read().split(); n=int(sh[0])
        imu=np.fromfile(d+'/imu.f64').reshape(-1,7)[:n*10]
        Wy=((imu[:,4:7].reshape(n,10,3).sum(1)*0.005)@Rci.T)[:,1]
        B=sat_bias(Wy[None],both=False)[0]
        g=Wy/0.05-B
        hit=((np.abs(g-0.639)<0.06)|(np.abs(g+0.657)<0.06)).mean()
        e=np.zeros(n); ee=0.6
        for k in range(n): ee+=0.2*(abs(Wy[k])/0.05-ee); e[k]=ee
        acc=np.linalg.norm(imu[:,1:4].reshape(n,10,3).mean(1),axis=1)
        rows.append((s,os.path.basename(d),hit,e.mean(),np.abs(B[-1]),acc.std()))
import collections
agg=collections.defaultdict(list)
for r in rows: agg[r[0].split('-',1)[1] if not r[0].startswith('s3') else 's3'].append(r[2:])
for k,v in sorted(agg.items()):
    v=np.array(v); print(f'{k:22s} n={len(v):3d} hitfrac mean {v[:,0].mean():.3f} min {v[:,0].min():.3f} max {v[:,0].max():.3f}  e mean {v[:,1].mean():.2f}  |b| {v[:,2].mean():.3f} accstd {v[:,3].mean():.2f}')
json.dump(rows,open('ood_rows.json','w'))
