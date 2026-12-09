import itertools, numpy as np, sys
from sim import *
t=np.arange(K)*DT
Wy=W[:,:,1]
def run(params):
    return np.concatenate([run1(params[i:i+128]) for i in range(0,len(params),128)])
def run1(params):  # params: list of dicts -> ATE (C,N)
    C=len(params); g=lambda k: np.array([p[k] for p in params])[:,None]
    s0,w0,tw,sig,lam=g('s0'),g('w0'),g('tw'),g('sig'),g('lam')
    psi=np.zeros((C,N)); px=np.zeros((C,N)); pz=np.zeros((C,N)); py=np.zeros((C,N)); e=np.full((C,N),0.6); a=DT/tw
    se=np.zeros((C,N))
    for k in range(K):
        se+=(px-P[None,:,k,0])**2+(py-P[None,:,k,1])**2+(pz-P[None,:,k,2])**2
        psi=psi+Wy[None,:,k]
        e=e+a*(np.abs(Wy[None,:,k])/DT-e)
        s=s0*np.clip(1-e/w0,0,1)*np.exp(-0.5*(sig*t[k])**2)
        px=px+DT*(s*np.sin(psi)-lam*(px-C0[0])); pz=pz+DT*(s*np.cos(psi)-lam*(pz-C0[2])); py=py+DT*(-lam*(py-C0[1]))
    return np.sqrt(se/K)
def summary(e):
    out={}
    for g,ss in GROUPS.items():
        for sub in ['dev','test']:
            m=np.isin(sets,[x for x in ss if sub in x]); out[g+'_'+sub]=e[...,m].mean(-1)
    for sub in ['dev','test']:
        out['W_'+sub]=0.5*out['room_'+sub]+0.25*out['wh_'+sub]+0.25*out['forest_'+sub]
    return out
if __name__=='__main__':
    grid=dict(s0=[0.6,0.8,1.0,1.2],w0=[0.6,0.7,0.8,1.0],tw=[0.25,0.5,1.0],sig=[0.01,0.02,0.03],lam=[0,0.01,0.02,0.04])
    params=[dict(zip(grid,v)) for v in itertools.product(*grid.values())]
    e=run(params); ref=ate(const())
    S=summary(e); R=summary(ref)
    np.save('tune1_e.npy',e)
    win=(e<ref).sum(-1); mr=(e/ref).max(-1)
    o=np.argsort(S['W_dev'])
    print('const', {k:round(float(v),3) for k,v in R.items()})
    for i in o[:25]:
        print(params[i], 'Wdev %.3f Wtest %.3f'%(S['W_dev'][i],S['W_test'][i]), 'room %.2f/%.2f wh %.2f/%.2f fo %.2f/%.2f'%(S['room_dev'][i],S['room_test'][i],S['wh_dev'][i],S['wh_test'][i],S['forest_dev'][i],S['forest_test'][i]),'win',win[i],'mr %.2f'%mr[i])
