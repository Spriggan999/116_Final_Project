from vis import *
ref=ate(const())
T2=loadvis('out_l2',2)
for Rn,Rs in [('RT',RT),('RG',RG)]:
  for tau in [0.5,2.0]:
    for s in [0.5,0.8]:
        report(ate(pipe(T2,Rs,'A',s=s,tau=tau)),f'{Rn} A s{s} tau{tau}',ref)
  for Zp in [2,4]:
     report(ate(pipe(T2,Rs,'B',Zp=Zp,tau=0.5)),f'{Rn} B Zp{Zp}',ref)
