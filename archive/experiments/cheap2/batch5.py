import numpy as np, glob, os, sys
sys.path.insert(0,'/var/tmp/realism-94445/cheap')
from load import Rci
from common import sat_bias
FE='/var/tmp/realism-94445/cheap2/gen'
sets=sys.argv[2:]; Ps=[];Qs=[];Ws=[];As=[];S=[];Nm=[]
for s in sets:
    for d in sorted(glob.glob(f'{FE}/{s}/*')):
        if not os.path.exists(d+'/imu.f64'): continue
        n=int(open(d+'/shape.txt').read().split()[0])
        if n<1200: print('short',d,n); continue
        n=1200
        gt=np.fromfile(d+'/gt.f64').reshape(-1,7)[:n]; imu=np.fromfile(d+'/imu.f64').reshape(-1,7)[:n*10]
        Ps.append(gt[:,:3]); Qs.append(gt[:,3:7]); Ws.append((imu[:,4:7].reshape(n,10,3).sum(1)*0.005)@Rci.T); As.append((imu[:,1:4].reshape(n,10,3).mean(1))@Rci.T)
        S.append(s); Nm.append(os.path.basename(d))
W=np.stack(Ws); B,H=sat_bias(W[:,:,1])
np.savez(sys.argv[1],P=np.stack(Ps),Q=np.stack(Qs),W=W,A=np.stack(As),sets=np.array(S),names=np.array(Nm),fx=np.zeros(len(S)),B=B)
print(len(S))
