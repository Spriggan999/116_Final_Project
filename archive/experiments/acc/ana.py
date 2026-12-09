import numpy as np, glob, sys, os
def load(set_, fl):
    L=[l.split()[1:] for l in open(f'logs/{set_}__{fl}.log') if l.startswith('W ')]
    a=np.array(L,float)
    d=f'/tmp/learned-94445/feeds/{set_}/{fl}/'
    ft=np.fromfile(d+'frame_times.f64'); gt=np.fromfile(d+'gt.f64').reshape(-1,7)[:,:3]
    return a,ft,gt
def gtpos(ft,gt,t): return gt[np.clip(np.searchsorted(ft,t-1e-4),0,len(ft)-1)]
def analyse(set_,fl,lags=(1,2,3),tau=None):
    a,ft,gt=load(set_,fl)
    t1,t0,T=a[:,0],a[:,1],a[:,2]; u=a[:,3:6]; dm=a[:,6]; nr=a[:,8]; Di=a[:,9:12]; sdd=a[:,15]
    dtrue=np.linalg.norm(gtpos(ft,gt,t1)-gtpos(ft,gt,t0),axis=1)
    m=u*(dm/sdd)[:,None]   # unit-depth displacement
    ok=(nr>=3)&(T>0.1)
    ktrue=np.median(dtrue[ok]/ (dm/sdd)[ok])   # true depth (median per window)
    Vv=m/T[:,None]; Vi=Di/T[:,None]
    num=den=dii=0
    idx=np.where(ok)[0]
    for L in lags:
        for i,j in zip(idx[L:],idx[:-L]):
            if t1[i]-t1[j]>0.35*L+0.1: continue
            dv=Vv[i]-Vv[j]; di=Vi[i]-Vi[j]
            num+=dv@di; den+=dv@dv; dii+=di@di
    s=num/den if den>0 else np.nan
    s2=dii/num if num>0 else np.nan
    s=np.sqrt(abs(s*s2))  if FLAG=='g' else (s2 if FLAG=='r' else s)
    return ktrue, s, np.median(sdd), np.mean(dtrue[ok]/T[ok])
if __name__=='__main__':
  FLAG=sys.argv[1]; sets=sys.argv[2:]
  for st in sets:
      R=[]
      for f in sorted(glob.glob(f'logs/{st}__*.log')):
          if '.tmp' in f: continue
          fl=f.split('__')[1][:-4]
          k,s,sd,sp=analyse(st,fl); R.append((k,s,sd,sp))
          print(f'{st:18s} {fl:30s} truedepth {k:6.2f} imu_s {s:6.2f} sd_adapt {sd:5.2f} speed {sp:4.2f}')
      R=np.array(R); print('  corr log', np.corrcoef(np.log(R[:,0]),np.log(np.abs(R[:,1])+1e-3))[0,1], 'median ratio', np.median(R[:,1]/R[:,0]))
  