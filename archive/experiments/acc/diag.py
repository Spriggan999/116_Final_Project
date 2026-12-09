# diag.py BIN SETDIR [SETDIR..]: per flight unaligned ATE, path ratio, best scale, best rotation angle, ATE after scale / rotation
import numpy as np, sys, subprocess, glob, os
b=sys.argv[1]; rows=[]
for sd in sys.argv[2:]:
  for d in sorted(glob.glob(sd+'/*/')):
    n=os.path.basename(d[:-1]); o=f'/var/tmp/acc-94445/tr/{os.path.basename(b)}__{n}.f64'
    r=subprocess.run([b,d,o],capture_output=True,text=True)
    e=np.fromfile(o).reshape(-1,13)[:,:3]; g=np.fromfile(d+'gt.f64').reshape(-1,7)[:,:3]
    ok=np.isfinite(e).all(1); e=e[ok]; g=g[:len(e)]
    de=np.linalg.norm(np.diff(e[::20],axis=0),axis=1).sum(); dg=np.linalg.norm(np.diff(g[::20],axis=0),axis=1).sum()
    s=(e*g).sum()/(e*e).sum(); ate=np.sqrt(((e-g)**2).sum(1).mean()); ate_s=np.sqrt(((s*e-g)**2).sum(1).mean())
    H=e.T@g; U,S,Vt=np.linalg.svd(H); D=np.eye(3); D[2,2]=np.sign(np.linalg.det(Vt.T@U.T)); R=Vt.T@D@U.T
    ang=np.degrees(np.arccos(np.clip((np.trace(R)-1)/2,-1,1))); ate_r=np.sqrt(((e@R.T-g)**2).sum(1).mean())
    # scale+rot (no translation)
    sr=(S*np.diag(D)).sum()/(e*e).sum(); ate_sr=np.sqrt(((sr*e@R.T-g)**2).sum(1).mean())
    rows.append((ate,de/dg,s,ang,ate_s,ate_r,ate_sr))
    print(f'{n:34s} ate {ate:6.2f} const {np.sqrt((g**2).sum(1).mean()):6.2f} path {de/dg:5.2f} scale {s:5.2f} ate_s {ate_s:6.2f} rot {ang:5.1f} ate_r {ate_r:6.2f} ate_sr {ate_sr:6.2f}',flush=True)
a=np.array(rows); print('MEAN ate %.3f path %.2f scale %.2f rot %.1f ate_s %.3f ate_r %.3f ate_sr %.3f'%tuple(a.mean(0)))
