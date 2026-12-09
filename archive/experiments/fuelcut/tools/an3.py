import numpy as np
d=np.load('prof/euroc-MH_01_easy-01.npz'); me=d['mem']; ph=d['ph']; fu=d['fuel']
fixed=[0,1,2,3,4,9,5,6,8,10,11]
k=fu.argmax()
for f in range(k-8,k+4):
    s=' '.join('%5d/%4d'%(me[f,m]/1e3, ph[f,m,fixed].sum()/1e3) for m in range(5))
    print(f, '%6d'%(fu[f]/1e3), s)
import sys
sys.path.insert(0,'tools')
names = {0:'pre',1:'imu',2:'trk',3:'tr3',4:'kfprep',9:'msearch',5:'tpl',6:'det',7:'sc7',8:'post8',10:'mapc',11:'out',63:'ens'}
SC='BASE FEAT DAMP CHOL SOLVE MBUILD MPREP MROWS MFIN BIMU MBF DROP0 DROWS DFIN DONE'.split()
for i,s in enumerate(SC): names[20+i]=s
for f,m in [(1144,0),(1144,1),(1142,2),(1145,2),(1144,2),(1143,2)]:
    p=ph[f,m]; idx=np.argsort(-p)[:10]
    print(f,m,me[f,m]//1000, ' '.join('%s:%d'%(names.get(i,i),p[i]//1000) for i in idx if p[i]>3000))
