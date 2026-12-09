import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, '/var/tmp/realism-94445/accuracy2/tools'); from diag import qmat
F = Path('/tmp/learned-94445/feeds'); D = Path('res/a2dump_p0')
for grp in [['s3-warehouse-dev','s3-warehouse-dev2'],['s3-forest-dev','s3-forest-dev2'],['s3-dev'],['real2-dev'],['r3-v7f-dev','r3-v8f-dev']]:
    V=[];H=[];AL=[];CR=[]
    for mf in sorted(D.glob('*.mem')):
        s, f = mf.stem.split('__', 1)
        if s not in grp: continue
        fe = F/s/f; n = int((fe/'shape.txt').read_text().split()[0]); g = np.fromfile(fe/'gt.f64').reshape(n, 7)
        cfg = json.loads((fe/'config.json').read_text()); Rci = np.array(cfg['T_cam_imu'])[:3,:3]
        imu = np.fromfile(fe/'imu.f64').reshape(-1,7); acc = imu[:100,1:4].mean(0)
        gw = qmat(g[:1,3:])[0] @ (Rci @ acc); gw /= np.linalg.norm(gw)
        M = np.fromfile(mf).reshape(-1, 5, 13); P = M[:, :, :3].mean(1); T = min(len(P), n); E = P[:T] - g[:T, :3]
        ev = E @ gw; eh = E - np.outer(ev, gw)
        # horizontal: along-track (velocity dir) vs cross-track
        vel = np.gradient(g[:T,:3], axis=0); vh = vel - np.outer(vel@gw, gw); nv = np.linalg.norm(vh,axis=1)+1e-9; u = vh/nv[:,None]
        al = np.sum(eh*u,1); cr = np.linalg.norm(eh - al[:,None]*u, axis=1)
        V.append(np.mean(ev**2)); H.append(np.mean(np.sum(eh**2,1))); AL.append(np.mean(al**2)); CR.append(np.mean(cr**2))
    V,H,AL,CR = map(np.array,(V,H,AL,CR)); t = V+H
    print(grp, 'n %d  mse share vertical %.2f horizontal %.2f (along-track %.2f cross %.2f)' % (len(V), V.sum()/t.sum(), H.sum()/t.sum(), AL.sum()/t.sum(), CR.sum()/t.sum()))
