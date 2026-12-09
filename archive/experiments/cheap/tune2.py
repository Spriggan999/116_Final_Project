import itertools, numpy as np, sys
from sim import *
from bsat import sat_bias
from tune1 import summary
t=np.arange(K)*DT
def run1(params,Wy,Wg):
    C=len(params); g=lambda k: np.array([p[k] for p in params])[:,None]
    s0,w0,tw,sig,lam=g('s0'),g('w0'),g('tw'),g('sig'),g('lam')
    psi=np.zeros((C,N)); px=np.zeros((C,N)); pz=np.zeros((C,N)); py=np.zeros((C,N)); e=np.full((C,N),0.6); a=DT/tw
    se=np.zeros((C,N))
    for k in range(K):
        se+=(px-P[None,:,k,0])**2+(py-P[None,:,k,1])**2+(pz-P[None,:,k,2])**2
        psi=psi+Wy[None,:,k]
        e=e+a*(np.abs(Wg[None,:,k])/DT-e)
        s=s0*np.clip(1-e/w0,0,1)*np.exp(-0.5*(sig*t[k])**2)
        px=px+DT*(s*np.sin(psi)-lam*(px-C0[0])); pz=pz+DT*(s*np.cos(psi)-lam*(pz-C0[2])); py=py+DT*(-lam*(py-C0[1]))
    return np.sqrt(se/K)
def run(params,Wy,Wg): return np.concatenate([run1(params[i:i+128],Wy,Wg) for i in range(0,len(params),128)])
def show(params,e,ref,top=15,key='W_dev'):
    S=summary(e); win=(e<ref).sum(-1); mr=(e/ref).max(-1)
    for i in np.argsort(S[key])[:top]:
        print(params[i], 'Wdev %.3f Wtest %.3f'%(S['W_dev'][i],S['W_test'][i]), 'room %.2f/%.2f wh %.2f/%.2f fo %.2f/%.2f'%(S['room_dev'][i],S['room_test'][i],S['wh_dev'][i],S['wh_test'][i],S['forest_dev'][i],S['forest_test'][i]),'win',win[i],'mr %.2f'%mr[i])
if __name__=='__main__':
    B=sat_bias(W[:,:,1],both=False); np.save('Bsat.npy',B)
    Wy=W[:,:,1]-B*DT
    grid=dict(s0=[0.6,0.8,1.0,1.2],w0=[0.7,0.8,1.0],tw=[0.25,0.5],sig=[0.0,0.005,0.01,0.02],lam=[0,0.01,0.02])
    params=[dict(zip(grid,v)) for v in itertools.product(*grid.values())]
    ref=ate(const())
    for nm,Wg in [('gate raw',W[:,:,1]),('gate corrected',Wy)]:
        e=run(params,Wy,Wg); print('==',nm); show(params,e,ref)
