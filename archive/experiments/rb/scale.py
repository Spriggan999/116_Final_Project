import numpy as np, sys, subprocess, glob, os
b=sys.argv[1]
for d in sorted(glob.glob(sys.argv[2]+'/*/')):
    o='/tmp/claude-94445/tr.f64'; r=subprocess.run([b,d,o],capture_output=True,text=True,env=dict(os.environ))
    a=np.fromfile(o).reshape(-1,9); e=a[:,1:4]; g=a[:,6:9]
    de=np.linalg.norm(np.diff(e[::20],axis=0),axis=1).sum(); dg=np.linalg.norm(np.diff(g[::20],axis=0),axis=1).sum()
    # best scale on positions (unaligned ATE with scale only)
    s=(e*g).sum()/(e*e).sum(); ate_s=np.sqrt(((s*e-g)**2).sum(1).mean())
    # heading: best yaw rotation about the vertical? camera frame c0 has y down approx; use full rotation via Kabsch (no scale)
    H=e.T@g; U,S,Vt=np.linalg.svd(H); R=Vt.T@U.T
    if np.linalg.det(R)<0: Vt[-1]*=-1; R=Vt.T@U.T
    ate_r=np.sqrt(((e@R.T-g)**2).sum(1).mean()); ang=np.degrees(np.arccos((np.trace(R)-1)/2))
    print(f'{os.path.basename(d[:-1]):30s} ate {r.stdout.split()[1]:>7s} const {np.sqrt((g**2).sum(1).mean()):6.2f} pathratio {de/dg:5.2f} bestscale {s:5.2f} ate_s {ate_s:6.2f} rot {ang:5.1f}deg ate_r {ate_r:6.2f}')
