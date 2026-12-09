from sim2 import *
D1=load('batch.npz'); D2=load('batch2.npz')
Z=np.load('sat12.npz'); B1=(Z['B1'],Z['H1']); B2=(Z['B2'],Z['H2'])
r1=const_ate(D1); r2=const_ate(D2)
base=dict(s0=0.8,w0=1.0,tw=0.25,sig=0.005,lam=0.01)
grid=[dict(base)]+[dict(base,h0=h0,h1=h1,hp=hp,K0=K0) for h0 in [0.05,0.1,0.15] for h1 in [0.2,0.25,0.3] for hp in [0.3] for K0 in [100,300] if h1>h0]
e1=run(D1,grid,B1); e2=run(D2,grid,B2)
L=np.array([s.split('-')[-1] for s in D2['sets']])
dev1=np.array(['dev' in s for s in D1['sets']])
def w1(e,m): 
    S=D1['sets']; r=[e[...,m&np.isin(S,ks)].mean(-1) for ks in [['s3-dev','s3-test'],['s3-warehouse-dev','s3-warehouse-test'],['s3-forest-dev','s3-forest-test']]]
    return 0.5*r[0]+0.25*r[1]+0.25*r[2]
print('const s3 dev %.3f test %.3f | rdrt all %.3f'%(w1(r1[None],dev1)[0],w1(r1[None],~dev1)[0],r2.mean()))
for i,p in enumerate(grid):
    lv={l:e2[i,L==l].mean().round(2) for l in ['Ldefault','Lwindy','Lnoisy','Lextreme','hard','xfast']}
    print({k:v for k,v in p.items() if k in ['h0','h1','K0']},'s3 dev %.3f test %.3f | rdrt all %.3f'%(w1(e1[i],dev1),w1(e1[i],~dev1),e2[i].mean()), lv)
print('const levels',{l:r2[L==l].mean().round(2) for l in ['Ldefault','Lwindy','Lnoisy','Lextreme','hard','xfast']})
