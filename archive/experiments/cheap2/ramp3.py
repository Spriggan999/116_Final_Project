from ramp2 import *
F1=runfeat(Dd)[...,1]
params=[dict(s0=s0,w0=1.0,up=99,a=0.5,f0=-1.5) for s0 in [0.7,0.75,0.8,0.85,0.9]]+[dict(s0=0.8,w0=1.0,up=99,a=0.0)]
E=run2(Dd,params,F1); show(Dd,params,E,top=10)
