# fuelph.py WASM PERIOD [feed]: per-phase max fuel (frame index mod PERIOD) with the official Sandbox
import sys, json, numpy as np, glob
from viobench.tools.runner.sandbox import Sandbox
w=sys.argv[1]; P=int(sys.argv[2]); feeds=sys.argv[3:] or sorted(glob.glob('/tmp/learned-94445/feeds/s3-warehouse-dev/*'))[:1]
for d in feeds:
    cfg=json.load(open(d+'/config.json')); n,h,ww,c,m=[int(x) for x in open(d+'/shape.txt').read().split()]
    imu=np.fromfile(d+'/imu.f64').reshape(m,7); ft=np.fromfile(d+'/frame_times.f64')
    sb=Sandbox(w); sb.init(cfg); frame=np.zeros((240,320,3),np.uint8)
    f=[]
    for k in range(n):
        r=sb.step(ft[k],frame,imu[10*k:10*k+10]); f.append(r.fuel)
    f=np.array(f); print('per phase max',[int(f[i::P].max()) for i in range(P)],'min',[int(f[i::P].min()) for i in range(P)], 'MAX',f.max(),'mean %.1f'%f.mean())
