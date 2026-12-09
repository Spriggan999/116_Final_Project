import numpy as np, glob
names = {0:'pre(0)',1:'tr1',2:'tr2',3:'tr3',4:'kfprep4',9:'msearch9',5:'tpl5',6:'det6',7:'sc7',8:'post8',10:'mapc10',11:'out11',63:'ens'}
SC='BASE FEAT DAMP CHOL SOLVE MBUILD MPREP MROWS MFIN BIMU MBF DROP0 DROWS DFIN DONE'.split()
for i,s in enumerate(SC): names[20+i]='sc_'+s
A=[];Hv=[];allph=[]
for f in sorted(glob.glob('prof/*.npz')):
    if f.endswith('t.npz'): continue
    d=np.load(f); me=d['mem'][50:]; ph=d['ph'][50:]
    allph.append(ph.reshape(-1,64)); A.append(me.reshape(-1))
P=np.concatenate(allph); M=np.concatenate(A)
hv=M>np.percentile(M,99)
print('member-frames', len(M), 'mean %.0f p99 %.0f' % (M.mean(), np.percentile(M,99)))
for i in np.argsort(-P.mean(0)):
    if P[:,i].mean()<500: continue
    print('%-12s mean %8.0f  heavy(p99+) %8.0f   max %8.0f  frac>0 %.2f' % (names.get(i,str(i)), P[:,i].mean(), P[hv,i].mean(), P[:,i].max(), (P[:,i]>0).mean()))
