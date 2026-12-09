import numpy as np, glob, os, sys
n=0
for f in glob.glob('/var/tmp/realism-94445/learnprior/data/*/*.npz'):
    try:
        d=dict(np.load(f))
        if 'imu' not in d: continue
        imu=d.pop('imu'); d['imu16']=imu[:,1:7].astype(np.float16); d['t0']=imu[0,0]; d['camw']=d['camw'].astype(np.float32)
        t=f[:-4]+'.tmp.npz'; np.savez(t, **d); os.replace(t, f); n+=1
    except Exception as e: print('skip', f, e)
print('converted', n)
