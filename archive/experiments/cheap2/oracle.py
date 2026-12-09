from common import *
D=s3(); V=targets(D); N,K=V.shape[:2]
base=follow(D,rule(D)); report('const',const_ate(D),D); report('rule',base,D)
gp=np.load(CH+'gp_pred_s3_aug.npy'); report('gp*1.1',follow(D,1.1*gp),D,base)
fw=np.maximum(V[...,2],0); report('true fwd',follow(D,fw),D,base)
report('true fwd sig0',follow(D,fw,sig=0),D,base)
report('true fwd+lat',follow(D,V[...,2],lat=V[...,0]),D,base)
report('true |vh| along nose',follow(D,np.hypot(V[...,0],V[...,2])),D,base)
for tau in [0.5,1.0,2.0,4.0]: report(f'true fwd ema{tau}',follow(D,ema(fw,tau,0.5)),D,base)
m=fw.mean(1,keepdims=True); report('per-flight mean fwd const',follow(D,np.broadcast_to(m,fw.shape)),D,base)
r=rule(D); sc=(fw*r).sum(1,keepdims=True)/(r*r).sum(1,keepdims=True); report('rule * per-flight LS scale',follow(D,r*sc),D,base)
print('mean fwd speed by set:',{s:round(float(fw[D['sets']==s].mean()),3) for s in np.unique(D['sets'])})
print('corr rule',np.corrcoef(r.ravel(),fw.ravel())[0,1],'corr gp',np.corrcoef(gp.ravel(),fw.ravel())[0,1])
