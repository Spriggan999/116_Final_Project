# fuel.py WASM [FEED_DIR ...]: per-step fuel with the official Sandbox on replay feeds (frame = zeros, real IMU/config). Prints max.
import sys, json, numpy as np, glob
from viobench.tools.runner.sandbox import Sandbox
w=sys.argv[1]; feeds=sys.argv[2:] or sorted(glob.glob('/tmp/learned-94445/feeds/s3-warehouse-dev/*'))[:1]
mx=0
for d in feeds:
    cfg=json.load(open(d+'/config.json')); n,h,ww,c,m=[int(x) for x in open(d+'/shape.txt').read().split()]
    imu=np.fromfile(d+'/imu.f64').reshape(m,7); ft=np.fromfile(d+'/frame_times.f64')
    sb=Sandbox(w); sb.init(cfg); frame=np.zeros((h if h==240 else 240,320,3),np.uint8)
    f=[]
    for k in range(n):
        r=sb.step(ft[k],frame,imu[10*k:10*k+10]); f.append(r.fuel)
    f=np.array(f); mx=max(mx,f.max()); print("by k%4:",[int(f[i::4].max()) for i in range(4)]); print(d.split('/')[-1],'max',f.max(),'mean %.0f'%f.mean(),'argmax',f.argmax(),'min',f.min())
print('MAX',mx)
