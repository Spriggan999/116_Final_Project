"""Unaligned ATE over the first T seconds (online estimator: prefix = what a T-second flight would give).
    python prefix7.py T SET...   (est cached in real3/est/<binsha>/<set>__<flight>.f64; checks full-length RMSE = host number)"""
import sys, subprocess, hashlib, numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
B = '/tmp/learned-94445/bin/host_vhix_vfy_os'; FEEDS = Path('/tmp/learned-94445/feeds')
h = hashlib.sha1(Path(B).read_bytes()).hexdigest()[:12]; C = Path('/var/tmp/realism-94445/real3/est') / h; C.mkdir(parents=True, exist_ok=True)
T = float(sys.argv[1])
def one(sd):
    s, d = sd; e = C / f'{s}__{d.name}.f64'; full = None
    if not e.exists():
        r = subprocess.run([B, str(d), str(e) + '.tmp'], capture_output=True, text=True); p = r.stdout.split(); full = float(p[p.index('rmse') + 1])
        Path(str(e) + '.tmp').rename(e)
    g = np.fromfile(d / 'gt.f64').reshape(-1, 7)[:, :3]; n = len(g); x = np.fromfile(e).reshape(n, -1)[:, :3]
    x = np.where(np.isfinite(x), x, 0); err = np.linalg.norm(x - g, axis=1); k = min(n, int(T * 20))
    return s, d.name, float(np.sqrt((err ** 2).mean())), float(np.sqrt((err[:k] ** 2).mean())), n / 20, full
fl = [(s, d) for s in sys.argv[2:] for d in sorted((FEEDS / s).iterdir()) if (d / 'frames.g8').exists()]
with ThreadPoolExecutor(10) as ex: res = list(ex.map(one, fl))
for s in sys.argv[2:]:
    r = [x for x in res if x[0] == s]; a = np.array([x[2] for x in r]); b = np.array([x[3] for x in r])
    chk = [abs(x[2] - x[5]) for x in r if x[5] is not None]
    print(f'{s:22s} n={len(r):2d} full mean {a.mean():.3f} med {np.median(a):.3f} | first {T:.0f} s mean {b.mean():.3f} med {np.median(b):.3f}  (len {np.mean([x[4] for x in r]):.0f} s; host-check max|d| {max(chk) if chk else 0:.4f})')
