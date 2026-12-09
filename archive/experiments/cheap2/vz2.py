exec(open('vz.py').read().split("print('const y msq'")[0])
print('const y msq', score(((P[:,:,1]-C0[1])**2).mean(1)))
# per-flight true bias: mean of au - true acc
bt=(au[:,5:-5]-acc_true[:,5:-5]).mean(1); print('per-flight bias mean %.3f std %.3f'%(bt.mean(),bt.std()))
def vyb(a,b,tv,lam):
    v=np.zeros(N); y=np.full(N,C0[1]); se=np.zeros(N)
    for k in range(K):
        se+=(y-P[:,k,1])**2; v=v*(1-DT/tv)+DT*(a[:,k]-b); y=y+DT*(-v-lam*(y-C0[1]))
    return se/K
for tv in [1e9,20,8,4]:
  for lam in [0,0.02,0.05]:
    print('oracle bias tv',tv,'lam',lam,score(vyb(au,bt,tv,lam)))
for b0 in [0.02,0.04]:
  for tv in [1e9,8,4,2]:
    for lam in [0,0.05]:
      print('fixed b',b0,'tv',tv,'lam',lam,score(vyb(au,b0,tv,lam)))
