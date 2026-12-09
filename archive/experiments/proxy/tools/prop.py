"""prop.py: which flight property makes a change matter? per-flight log ratio (draw-averaged) of CMP vs features; Spearman + tercile means.
usage: prop.py A B [set-prefix]   models as in s5an.MOD (e.g. D1 DmMP, v4 D, D Dg)"""
import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, '/var/tmp/realism-94445/proxy/tools')
sys.argv, args = sys.argv[:1], sys.argv[1:]
import s5an
a, b = args[0], args[1]; pre = args[2] if len(args) > 2 else 's5-'
FD = Path('/dev/shm/proxy/feeds'); OLD = Path('/tmp/learned-94445/feeds')
def feats(key):
    s, f = key.split('__'); d = FD / s / f if (FD / s / f).exists() else OLD / s / f
    n = int((d / 'shape.txt').read_text().split()[0]); g = np.fromfile(d / 'gt.f64').reshape(n, 7); p = g[:, :3] - g[0, :3]
    v = np.linalg.norm(np.diff(p, axis=0), axis=1) / 0.05; q = g[:, 3:]
    dots = np.abs((q[1:] * q[:-1]).sum(1)).clip(0, 1); om = 2 * np.arccos(dots) / 0.05
    cfg = json.loads((d / 'config.json').read_text()); fov = 2 * np.degrees(np.arctan(cfg['width'] / 2 / cfg['fx']))
    return dict(rms_speed=np.sqrt((v ** 2).mean()), path=v.sum() * 0.05, oRMS=np.sqrt((np.linalg.norm(p, axis=1) ** 2).mean()),
                rms_omega=np.sqrt((om ** 2).mean()), fov=fov, v_start=v[:20].mean(), p90_speed=np.percentile(v, 90))
L = s5an.L; n = 4 if a == 'D1' or b.startswith('Dm') else 8
ks = [k for k in L[a] if k.startswith(pre) and s5an.full(a, k, n) and s5an.full(b, k, n)]
lr = np.array([np.log(np.mean(L[b][k]) / np.mean(L[a][k])) for k in ks]); F = [feats(k) for k in ks]
print(f'{b}/{a} on {pre}*: {len(ks)} flights, mean log ratio {lr.mean():+.3f}')
def spearmanr(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y)); r = np.corrcoef(rx, ry)[0, 1]
    rng = np.random.default_rng(0); null = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(2000)])
    return r, (np.abs(null) >= abs(r)).mean()
for f in F[0]:
    x = np.array([d[f] for d in F]); r, pv = spearmanr(x, lr); t = np.quantile(x, [1/3, 2/3])
    lo, mi, hi = lr[x <= t[0]].mean(), lr[(x > t[0]) & (x <= t[1])].mean(), lr[x > t[1]].mean()
    print(f'  {f:10s} rho {r:+.2f} (p {pv:.2f})  tercile mean log ratio {lo:+.3f} {mi:+.3f} {hi:+.3f}  (cuts {t[0]:.2f} {t[1]:.2f})')
