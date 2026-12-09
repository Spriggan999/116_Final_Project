import sys,numpy as np
exec(open('dtf.py').read().split('if __name__')[0])
def chk(r):
    est=r[:,:3]; tru=r[:,6:9]; sp=np.linalg.norm(tru,axis=1); m=sp>0.3
    cos=(est*tru).sum(1)/np.maximum(np.linalg.norm(est,axis=1),1e-9)/np.maximum(sp,1e-9)
    es=np.array([est[i:i+10].mean(0) for i in range(len(est)-10)]); ts=np.array([tru[i:i+10].mean(0) for i in range(len(est)-10)])
    c2=(es*ts).sum(1)/np.maximum(np.linalg.norm(es,axis=1),1e-9)/np.linalg.norm(ts,axis=1); m2=np.linalg.norm(ts,axis=1)>0.3
    return np.median(cos[m]),np.median(c2[m2]),c2[m2].mean()
if __name__=='__main__':
    import time
    for d in sys.argv[2:]:
        t=time.time(); r=run(d,**eval('dict('+sys.argv[1]+')')); print(d.split('/')[-1], 'cos1 %.2f cos10 %.2f mean10 %.2f'%chk(r), 'dw',np.round(r[:,3:6].mean(0)/0.05,3),'n',r[:,9].mean(), '%.0fs'%(time.time()-t),flush=True)
