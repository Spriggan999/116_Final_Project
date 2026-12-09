"""errt.py FEED EST.f64... : unaligned position error |est - gt| at t = 3,5,10,20,40,60 s and scale ratio of path length."""
import sys, numpy as np
from pathlib import Path
f = Path(sys.argv[1]); n = int((f / 'shape.txt').read_text().split()[0]); gt = np.fromfile(f / 'gt.f64').reshape(n, 7)
for e in sys.argv[2:]:
    E = np.fromfile(e).reshape(n, -1); d = np.linalg.norm(E[:, :3] - gt[:, :3], axis=1)
    ts = [60, 100, 200, 400, 800, n - 1]
    # ratio of displacement norms from start
    r = [np.linalg.norm(E[k, :3]) / max(1e-6, np.linalg.norm(gt[k, :3])) for k in ts]
    print(Path(e).name[:22], 'err', ' '.join(f'{d[k]:.3f}' for k in ts), '| |p|/|gt|', ' '.join(f'{x:.3f}' for x in r), '| rmse %.3f' % np.sqrt((d ** 2).mean()))
