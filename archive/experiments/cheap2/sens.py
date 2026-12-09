from common import *
D=s3(); V=targets(D); N,K=V.shape[:2]; fw=np.maximum(V[...,2],0)
gp=1.1*np.load(CH+'gp_pred_s3_aug.npy')
base=follow(D,gp); report('gp',base,D)
for s in [0.6,0.8,1.2]: report(f'true fwd x{s}',follow(D,s*fw),D,base)
rng=np.random.default_rng(0)
report('true fwd + white 0.3',follow(D,fw+0.3*rng.normal(size=fw.shape)),D,base)
sc=(fw*gp).sum(1,keepdims=True)/(gp*gp).sum(1,keepdims=True); report('gp * per-flight LS scale',follow(D,gp*sc),D,base)
print('gp/true integrated ratio per set', {s:np.round(np.median(gp[D['sets']==s].sum(1)/fw[D['sets']==s].sum(1)),2) for s in np.unique(D['sets'])})
print('ratio spread', np.round(np.percentile(gp.sum(1)/fw.sum(1),[10,50,90]),2))
# lowpass error: true + (gp - true) lowpassed vs highpassed
err=gp-fw; lo=ema(err,2.0,0); report('true + lowpass(gp err,2s)',follow(D,fw+lo),D,base); report('true + highpass(gp err)',follow(D,fw+err-lo),D,base)
