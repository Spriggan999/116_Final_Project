"""drag.py SET... : regress body-frame specific force (frame-mean IMU accel minus fitted ba) on body-frame GT velocity, per axis."""
import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, '/var/tmp/realism-94445/oracle2/an')
FE = Path('/tmp/learned-94445/feeds'); OR = Path('/tmp/or2-94445/imu')
def q2m(q):
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w), 2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w), 2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], 1).reshape(-1, 3, 3)
for s in sys.argv[1:]:
    X = []; Y = []
    for f in sorted((FE / s).iterdir()):
        jf = OR / f'{s}__{f.name}.json'
        if not jf.exists(): continue
        side = json.loads(jf.read_text()); ba = np.array(side['ba'])
        n = int((f / 'shape.txt').read_text().split()[0])
        gt = np.fromfile(f / 'gt.f64').reshape(n, 7); ft = np.fromfile(f / 'frame_times.f64'); imu = np.fromfile(f / 'imu.f64').reshape(-1, 7)
        Rci = np.array(json.loads((f / 'config.json').read_text())['T_cam_imu'])[:3, :3]
        Rw = np.einsum('ji,njk,kl->nil', Rci, q2m(gt[:, 3:]), Rci); p = gt[:, :3] @ Rci
        v = np.gradient(p, ft, axis=0); vb = np.einsum('nji,nj->ni', Rw, v)
        m = len(imu) // 10 * 10; am = imu[:m, 1:4].reshape(-1, 10, 3).mean(1) - ba
        k = min(len(am), n - 1); X.append(vb[1:k+1][30:]); Y.append(am[:k][30:])
    X = np.concatenate(X); Y = np.concatenate(Y)
    print(s, 'n', len(X), ' corr(f_i, v_j):')
    for i in range(3):
        c = [np.corrcoef(Y[:, i], X[:, j])[0, 1] for j in range(3)]
        sl = np.polyfit(X[:, i], Y[:, i], 1)[0]
        print(f'   f{i}: ' + ' '.join(f'{x:+.2f}' for x in c) + f'  slope f{i}/v{i} {sl:+.3f}  sd f {Y[:, i].std():.3f}  sd v {X[:, i].std():.3f}')
