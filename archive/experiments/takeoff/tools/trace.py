"""trace.py BIN SET FLIGHT [SKIP]: run a TO_DBG host binary, print depth-prior centre / window median depth / adaptation count
and est/true displacement ratio over time (relative to frame 0)."""
import sys, os, subprocess, numpy as np
from pathlib import Path
F = Path('/tmp/learned-94445/feeds'); b, s, f = sys.argv[1:4]; sk = sys.argv[4] if len(sys.argv) > 4 else '0'
b = b if '/' in b else '/tmp/learned-94445/bin/' + b
feed = F / s / f; n = int((feed / 'shape.txt').read_text().split()[0]); g = np.fromfile(feed / 'gt.f64').reshape(n, 7)[:, :3]
ef = f'/tmp/takeoff-tr-{os.getpid()}.f64'; env = dict(os.environ, VR_SKIP=sk)
r = subprocess.run([b, str(feed), ef], capture_output=True, text=True, env=env)
E = np.fromfile(ef).reshape(-1, 13)[:, :3] if os.path.exists(ef) else None
if os.path.exists(ef): os.unlink(ef)
T = {}
for l in r.stderr.splitlines():
    p = l.split()
    if p and p[0] == 'TO': T[int(p[1])] = [float(x) for x in p[2:]]
k0 = next((k for k in range(n) if np.linalg.norm(g[k] - g[0]) > 0.05), -1)
print(f'{s}/{f}: takeoff (5 cm) at {k0 / 20:.2f} s; rmse line: ' + ' '.join(r.stdout.split()[:8]))
for t in (0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 7, 10, 20, 40):
    k = int(t * 20)
    if k >= n or k not in T: continue
    dg = np.linalg.norm(g[k] - g[0]); de = np.linalg.norm(E[k] - E[0]) if E is not None else 0
    c = T[k]; print(f'  t {t:5.1f} centre {c[0]:6.2f} davg {c[1]:6.2f} v2 {c[2]:5.2f} nlam {int(c[3]):3d} med_depth {c[4]:6.2f} nad {int(c[5]):4d} | true {dg:5.2f} m ratio {de / max(dg, 1e-6):5.3f}')
