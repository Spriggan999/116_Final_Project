from gp2 import *
D=s3(); dev=np.array(['dev' in s for s in D['sets']]); Dd={k:(v[dev] if hasattr(v,'shape') and v.shape[:1]==dev.shape else v) for k,v in D.items()}
base=follow(Dd,rule(Dd))
def rep(nm,e):
    d,rd=Wsum(e,Dd['sets'],np.ones(len(e),bool)); print(f'{nm:50s} dev W {d:.3f} {np.round(rd,2)} all {e.mean():.3f} win {(e<base).sum()}/{len(e)}',flush=True)
for ts in [('tr','rdag'),('tr','rdL','adev')]:
    for which in [['thr'],['cy','thr'],['thr','tr']]:
        for ell in [8.0,12.0]:
            m=train(which,ts,ell=ell); pr=predict(m,Dd,which)
            for g in [1.0,1.1,1.2]: rep(f'{"+".join(ts)} {"+".join(which)} ell{ell} g{g}',follow(Dd,g*pr))
