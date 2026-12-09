"""comb lib: ensemble RMSE from stored member trajectories (mean of finite member positions per frame; none -> 0 output)."""
import numpy as np
from pathlib import Path
from functools import lru_cache
FEEDS = Path('/tmp/learned-94445/feeds'); T = Path('/tmp/fin-94445/traj')
REALD = {'m3x': Path('/var/tmp/realism-94445/realfix/feeds/m3x'), 'euroc-mh': Path('/var/tmp/realism-94445/real/feeds/euroc-mh')}

def feed(s, f):
    return (REALD[s] if s in REALD else FEEDS / s) / f

@lru_cache(maxsize=None)
def gt(s, f, k):
    d = feed(s, f); n = int((d / 'shape.txt').read_text().split()[0])
    g = np.fromfile(d / 'gt.f64').reshape(n, 7)
    if k <= 0: return g[:, :3].copy()
    x, y, z, w = g[k, 3:]
    R0 = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    return (g[k:, :3] - g[k, :3]) @ R0

_c = {}
def traj(tag, key):
    if (tag, key) not in _c: _c[(tag, key)] = np.load(T / tag / f'{key}.npy').astype(np.float64)
    return _c[(tag, key)]

def rmse(tags, key):
    s, f, k = key.split('__'); k = int(k[1:])
    P = np.stack([traj(t, key) for t in tags]); ok = np.isfinite(P).all(2)
    cnt = ok.sum(0); S = np.where(ok[..., None], P, 0).sum(0)
    E = np.where(cnt[:, None] > 0, S / np.maximum(cnt, 1)[:, None], 0.0)
    G = gt(s, f, k); return float(np.sqrt(np.mean(np.sum((E - G) ** 2, 1))))

def keys(tag):
    return sorted(p.stem for p in (T / tag).glob('*.npy') if not p.stem.endswith('.part'))
