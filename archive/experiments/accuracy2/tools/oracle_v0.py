"""oracle_v0.py BIN: run BIN with RF_V0 = true initial camera-frame velocity for every rdev real run with start > 0 (and forest/euroc skip 0)."""
import sys, os, json, subprocess, numpy as np
sys.path.insert(0, '/var/tmp/realism-94445/accuracy2/tools'); from diag import qmat; from ev import suite
from concurrent.futures import ThreadPoolExecutor
b = sys.argv[1]; ref = sys.argv[2]
def one(j):
    g, rec, feed, k0 = j
    n = int((feed / 'shape.txt').read_text().split()[0]); gt = np.fromfile(feed / 'gt.f64').reshape(n, 7)
    R0 = qmat(gt[k0:k0 + 1, 3:])[0]; v = R0.T @ (gt[k0 + 2, :3] - gt[k0, :3]) / 0.1
    out = []
    for bb, extra in ((b, {'RF_V0': f'{v[0]},{v[1]},{v[2]}'}), (ref, {})):
        env = dict(os.environ, VR_SKIP=str(k0), **extra)
        r = subprocess.run([bb, str(feed)], capture_output=True, text=True, env=env).stdout.split()
        out.append(float(r[r.index('rmse') + 1]))
    return rec, k0, np.linalg.norm(v), out
jobs = [j for j in suite('rdev')]
with ThreadPoolExecutor(3) as p: res = list(p.map(one, jobs))
A = np.array([r[3] for r in res])
for r in res: print(f'{r[0][:32]:32s} s{r[1]:5d} v0 {r[2]:4.2f}  oracle {r[3][0]:6.3f} ref {r[3][1]:6.3f}')
mv = np.array([r[2] for r in res]) > 0.3
print('moving starts', mv.sum(), 'oracle', A[mv, 0].mean(), 'ref', A[mv, 1].mean())
print('static starts', (~mv).sum(), 'oracle', A[~mv, 0].mean(), 'ref', A[~mv, 1].mean())
