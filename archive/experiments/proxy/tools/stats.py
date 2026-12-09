"""stats.py SET [SET...]: per-set motion stats from feed GT: rms speed, origin RMS (|p - p0| over flight), duration."""
import sys, os, numpy as np
from pathlib import Path
F = Path(f'/tmp/learned-{os.getuid()}/feeds')
def one(f):
    n = int((f / 'shape.txt').read_text().split()[0]); g = np.fromfile(f / 'gt.f64').reshape(n, 7)
    p = g[:, :3] - g[0, :3]; v = np.diff(p, axis=0) / 0.05
    return np.sqrt((np.linalg.norm(v, axis=1) ** 2).mean()), np.sqrt((np.linalg.norm(p, axis=1) ** 2).mean()), n * 0.05
for s in sys.argv[1:]:
    d = Path(s) if '/' in s else F / s
    r = np.array([one(f) for f in sorted(d.iterdir()) if (f / 'gt.f64').exists()])
    if len(r): print(f'{d.name:22s} n={len(r):3d} rms_speed {r[:,0].mean():.2f} (min {r[:,0].min():.2f} max {r[:,0].max():.2f})  originRMS {r[:,1].mean():.2f} (max {r[:,1].max():.2f})  dur {r[:,2].mean():.0f}s')
