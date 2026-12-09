import numpy as np, glob, os, json
from load import Rci
FE='/tmp/learned-94445/feeds'
sets=[s for s in sorted(os.listdir(FE)) if s in ('train-hard','train-med','train-xfast')]
Ps=[];Qs=[];Ws=[];As=[];S=[];Nm=[]
for s in sets:
    for d in sorted(glob.glob(f'{FE}/{s}/*')):
        if not os.path.exists(d+'/imu.f64'): continue
        sh=open(d+'/shape.txt').read().split(); n=int(sh[0])
        if n<1200: print('short',d,n); continue
        n=1200
        gt=np.fromfile(d+'/gt.f64').reshape(-1,7)[:n]; imu=np.fromfile(d+'/imu.f64').reshape(-1,7)[:n*10]
        Ps.append(gt[:,:3]); Qs.append(gt[:,3:7]); Ws.append((imu[:,4:7].reshape(n,10,3).sum(1)*0.005)@Rci.T); As.append((imu[:,1:4].reshape(n,10,3).mean(1))@Rci.T)
        S.append(s); Nm.append(os.path.basename(d))
np.savez('batch3.npz',P=np.stack(Ps),Q=np.stack(Qs),W=np.stack(Ws),A=np.stack(As),sets=np.array(S),names=np.array(Nm),fx=np.zeros(len(S)))
print(len(S))
