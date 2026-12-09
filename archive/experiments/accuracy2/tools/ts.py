"""ts.py EST_F64 FEED SKIP [step]: time series est vs gt (gt rebased at SKIP): pos err, speed est/gt, tilt err, heading err (deg)."""
import sys, json, numpy as np
sys.path.insert(0, '/var/tmp/realism-94445/accuracy2/tools'); from diag import qmat
ef, feed, k0 = sys.argv[1], sys.argv[2], int(sys.argv[3]); st = int(sys.argv[4]) if len(sys.argv) > 4 else 10
n = int(open(feed + '/shape.txt').read().split()[0]); gt = np.fromfile(feed + '/gt.f64').reshape(n, 7)[k0:]; e = np.fromfile(ef).reshape(n, -1)[k0:]
cfg = json.load(open(feed + '/config.json')); Rci = np.array(cfg['T_cam_imu'])[:3, :3]
imu = np.fromfile(feed + '/imu.f64').reshape(-1, 7); ft = np.fromfile(feed + '/frame_times.f64')[k0:]
R0 = qmat(gt[:1, 3:])[0]; G = (gt[:, :3] - gt[0, :3]) @ R0; Rg = np.einsum('ji,njk->nik', R0, qmat(gt[:, 3:])); Re = qmat(e[:, 3:7])
# gravity in c0 from GT orientation: use world z of the GT source? unknown -> use mean accel over the whole flight rotated by GT orientation
i = np.searchsorted(imu[:, 0], ft); i = np.clip(i, 0, len(imu) - 1)
aw = np.einsum('nij,jk,nk->ni', Rg, Rci, imu[i, 1:4]); g = aw.mean(0); g /= np.linalg.norm(g)
for k in range(0, len(G), st):
    Rerr = Re[k] @ Rg[k].T; w = np.array([Rerr[2, 1] - Rerr[1, 2], Rerr[0, 2] - Rerr[2, 0], Rerr[1, 0] - Rerr[0, 1]]) / 2
    hd = np.degrees(np.arcsin(np.clip(w @ g, -1, 1))); tl = np.degrees(np.linalg.norm(w - (w @ g) * g))
    a, b = max(k - 2, 0), min(k + 2, len(G) - 1); gv = (G[b] - G[a]) / (0.05 * (b - a)); ev = (e[b, :3] - e[a, :3]) / (0.05 * (b - a))
    print(f'{k:5d} t {0.05*k:5.1f} err {np.linalg.norm(e[k,:3]-G[k]):5.2f}  spd est {np.linalg.norm(ev):4.2f} gt {np.linalg.norm(gv):4.2f}  vel-err {np.linalg.norm(ev-gv):4.2f} tilt {tl:5.2f} head {hd:6.2f}  |a| {np.linalg.norm(imu[i[k],1:4]):5.1f}')
