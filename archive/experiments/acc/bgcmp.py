import numpy as np, json, sys, glob, subprocess
exec(open('roterr.py').read().split('b=sys.argv[1]')[0])
B=sys.argv[1]
def truebias(d):
    c=json.load(open(d+'/config.json')); Rci=np.array(c['T_cam_imu'])[:3,:3]
    ft=np.fromfile(d+'/frame_times.f64'); g=np.fromfile(d+'/gt.f64').reshape(-1,7); imu=np.fromfile(d+'/imu.f64').reshape(-1,7)
    R=q2m(g[:,3:7]); w=logm(R[:-1].transpose(0,2,1)@R[1:])/np.diff(ft)[:,None]@Rci
    idx=np.searchsorted(ft,imu[:,0])-1; ok=(idx>=0)&(idx<len(ft)-1)
    return (imu[ok,4:7]-w[idx[ok]]).mean(0), w.mean(0), np.abs(w).mean(0)
E=[]
for s in sys.argv[2:]:
    for d in sorted(glob.glob(f'/tmp/learned-94445/feeds/{s}/*/')):
        if '.tmp' in d: continue
        r=subprocess.run([B,d],capture_output=True,text=True)
        L=[l.split() for l in r.stderr.splitlines() if l.startswith('B ')]
        bz=[float(l[4]) for l in L]; t=[float(l[1]) for l in L]
        tb,wm,wa=truebias(d[:-1]); E.append((bz[-1]-tb[2], wm[2], wa[2], tb[2], bz[-1]))
        i30=np.searchsorted(t,30)
        print(f'{s:16s} {d.split("/")[-2]:30s} true {tb[0]:+.4f} {tb[1]:+.4f} {tb[2]:+.4f}  est_z@30s {bz[min(i30,len(bz)-1)]:+.4f} @end {bz[-1]:+.4f}  rows {L[-1][5]}')

E=np.array(E); print('corr(err, mean wz)', np.corrcoef(E[:,0],E[:,1])[0,1], 'slope', np.polyfit(E[:,1],E[:,0],1)); print('corr(est,true)',np.corrcoef(E[:,3],E[:,4])[0,1], 'slope est~true', np.polyfit(E[:,3],E[:,4],1)); print('mean |wz|', E[:,2].mean(), 'rms err', np.sqrt((E[:,0]**2).mean()), 'rms true', np.sqrt((E[:,3]**2).mean()))
