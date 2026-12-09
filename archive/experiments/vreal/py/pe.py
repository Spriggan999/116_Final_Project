"""pe.py: perturbation evals.  pe.py run BIN 'ENV1=a ENV2=b' SET... [--w 6]  -> per-flight ATE (cached)
   pe.py cmp  BINA 'ENVA' BINB 'ENVB' SET...                                    -> paired table B - A
Cache: /var/tmp/realism-94445/vreal/cache/<binsha>/<envtag>/<set>__<flight>.txt ; feeds from /tmp/learned-94445/feeds/<set>."""
import sys, os, hashlib, subprocess, numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
FEEDS = Path('/tmp/learned-94445/feeds'); CACHE = Path('/var/tmp/realism-94445/vreal/cache')
BIN = Path('/tmp/learned-94445/bin')
_sha = {}
S3 = os.environ.get('PE_S3') == '1'
def sha(b):
    if b not in _sha: _sha[b] = hashlib.sha1(Path(b).read_bytes()).hexdigest()[:12]
    return _sha[b]
def binpath(b): return str(b if '/' in b else BIN / ('host_vreal_' + b))
def flights(sets): return [(s, d) for s in sets for d in sorted((FEEDS / s).iterdir()) if (d / 'frames.g8').exists()]
def one(b, envs, s, d):
    tag = envs.replace(' ', '_').replace('=', '-').replace(',', 'c') or 'none'
    key = CACHE / sha(b) / tag / (f'{s}__{d.name}' + ('.s3.txt' if S3 else '.txt'))
    if key.exists(): return float(key.read_text().split()[1]), int(key.read_text().split()[3])
    env = dict(os.environ); env.update(dict(kv.split('=', 1) for kv in envs.split()))
    ef = f'/dev/shm/pe_est_{os.getpid()}_{abs(hash((b, envs, s, d.name)))}.f64'
    r = subprocess.run([b, str(d)] + ([ef] if S3 else []), capture_output=True, text=True, env=env, timeout=3000)
    try:
        p = r.stdout.split(); v, n = float(p[p.index('rmse') + 1]), int(p[p.index('frames') + 1])
        if S3: v = sim3(ef, d)
    except Exception: v, n = float('nan'), 0
    if S3 and os.path.exists(ef): os.remove(ef)
    key.parent.mkdir(parents=True, exist_ok=True); key.write_text(f'rmse {v} frames {n}\n'); return v, n
def sim3(ef, d):   # Sim(3)-aligned position ATE (Umeyama with scale) over the frames with finite estimates
    e = np.fromfile(ef, dtype=np.float64); g = np.fromfile(d / 'gt.f64', dtype=np.float64).reshape(-1, 7)
    e = e.reshape(len(g), -1)[:, :3]; g = g[:, :3]; m = np.isfinite(e).all(1); e, g = e[m], g[m]
    me, mg = e.mean(0), g.mean(0); E, G = e - me, g - mg
    U, S, Vt = np.linalg.svd(G.T @ E / len(e)); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt; c = (S * np.diag(D)).sum() / (E ** 2).sum(1).mean()
    a = (c * (R @ E.T)).T + mg
    return float(np.sqrt(((a - g) ** 2).sum(1).mean()))
def run(b, envs, sets, w):
    fl = flights(sets)
    with ThreadPoolExecutor(w) as ex: res = list(ex.map(lambda x: one(b, envs, *x), fl))
    return fl, np.array([r[0] for r in res]), np.array([r[1] for r in res])
def main():
    a = sys.argv[1:]; w = 6
    if '--w' in a: i = a.index('--w'); w = int(a[i + 1]); del a[i:i + 2]
    pf = '--pf' in a
    if pf: a.remove('--pf')
    if a[0] == 'run':
        b, envs, sets = binpath(a[1]), a[2], a[3:]
        fl, v, n = run(b, envs, sets, w)
        for s in sets:
            m = np.array([x[0] == s for x in fl]); print(f'{s:22s} n={m.sum():3d} mean {v[m].mean():.3f} median {np.median(v[m]):.3f}')
        print(f'ALL n={len(v)} mean {v.mean():.4f}')
    else:
        ba, ea, bb, eb, sets = binpath(a[1]), a[2], binpath(a[3]), a[4], a[5:]
        fl, x, _ = run(ba, ea, sets, w); _, y, nb = run(bb, eb, sets, w)
        print(f'== B {Path(bb).name} [{eb}] vs A {Path(ba).name} [{ea}]')
        for s in sets + ['ALL']:
            m = np.array([f[0] == s or s == 'ALL' for f in fl]); d = y[m] - x[m]; n = m.sum()
            se = d.std(ddof=1) / np.sqrt(n) if n > 1 else 0
            print(f'  {s:22s} n={n:3d}  A {x[m].mean():6.3f}  B {y[m].mean():6.3f}  diff {d.mean():+.4f} (se {se:.4f})  better {int((d < 0).sum())}/{n}  rel {100*d.mean()/x[m].mean():+.1f}%')
            if pf and s != 'ALL':
                for f, xx, yy in zip([f for f in fl if f[0] == s], x[m], y[m]): print(f'      {f[1].name:34s} {xx:7.3f} {yy:7.3f}')
main()
