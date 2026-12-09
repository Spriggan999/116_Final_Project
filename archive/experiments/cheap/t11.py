from imu1 import *
ref=ate(const())
for s0 in [0.6,0.9,1.2]:
  for w0 in [0.6,0.8]:
    for sig,lam in [(0.03,0.02),(0.02,0.02),(0.03,0.0)]:
        report(ate(follow(RG,s0,w0,sig=sig,lam=lam)),f'gyro s0{s0} w0{w0} sig{sig} lam{lam}',ref)
