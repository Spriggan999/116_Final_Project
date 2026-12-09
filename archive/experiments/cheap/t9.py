from vis import *
ref=ate(const())
T2=loadvis('out_l2',2); T1=loadvis('out_l1',1)
for Tn,T in [('T2',T2),('T1',T1)]:
  for Rn,Rs in [('RT',RT),('RG',RG)]:
    for tau in [0.25,1.0]:
      for s in [0.4,0.6]:
        report(ate(pipe(T,Rs,'A',s=s,tau=tau)),f'{Tn} {Rn} A s{s} tau{tau}',ref)
