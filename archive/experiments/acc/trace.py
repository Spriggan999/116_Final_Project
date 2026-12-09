import numpy as np, sys, subprocess
from ana import gtpos
b,d=sys.argv[1],sys.argv[2]
r=subprocess.run([b,d],capture_output=True,text=True)
a=np.array([l.split()[1:] for l in r.stderr.splitlines() if l.startswith('W ')],float)
ft=np.fromfile(d+'/frame_times.f64'); gt=np.fromfile(d+'/gt.f64').reshape(-1,7)[:,:3]
t1,t0,T=a[:,0],a[:,1],a[:,2]; dm=a[:,6]; sdd=a[:,15]; Di=a[:,9:12]
dt=np.linalg.norm(gtpos(ft,gt,t1)-gtpos(ft,gt,t0),axis=1)
m=dm/sdd
vt=(gtpos(ft,gt,t1)-gtpos(ft,gt,t0))/T[:,None]; vi=Di/T[:,None]
for k in range(0,len(a),int(sys.argv[3]) if len(sys.argv)>3 else 8):
    sl=slice(max(0,k-8),k+1)
    print(f't {t1[k]:5.1f} depth {sdd[k]:5.2f} truedepth(med8) {np.median(dt[sl]/m[sl]):5.2f} |vtrue| {np.linalg.norm(vt[k]):4.2f} |vimu| {np.linalg.norm(vi[k]):5.2f}')
print(r.stdout)
