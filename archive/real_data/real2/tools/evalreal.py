"""Host replay on real-world feed sets: unaligned ATE (host_run's number) + Sim(3)-aligned ATE (the official metric) + drift/m.
    python3 evalreal.py BIN --sets real-euroc-vr-dev ... [--workers 4] [--per-flight]
Cache: /var/tmp/realism-94445/real2/evalcache/<binhash>/<set>__<flight>.json"""
import argparse, hashlib, json, os, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
FEEDS = Path(f'/tmp/learned-{os.getuid()}/feeds'); CACHE = Path('/var/tmp/realism-94445/real2/evalcache')


def sim3_ate(est, gt):
    mu_e, mu_g = est.mean(0), gt.mean(0); E, G = est - mu_e, gt - mu_g
    U, S, Vt = np.linalg.svd(G.T @ E / len(E)); D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0: D[2, 2] = -1
    R = U @ D @ Vt; var = (E ** 2).sum() / len(E); s = np.trace(np.diag(S) @ D) / max(var, 1e-12)
    al = s * est @ R.T + (mu_g - s * R @ mu_e)
    return float(np.sqrt(np.mean(np.sum((al - gt) ** 2, 1)))), float(s)


def run(b, h, feed):
    key = CACHE / h / f'{feed.parent.name}__{feed.name}.json'
    if key.exists(): return json.loads(key.read_text())
    n = int((feed / 'shape.txt').read_text().split()[0])
    with tempfile.TemporaryDirectory(dir='/var/tmp/realism-94445/real2') as td:
        ef = Path(td) / 'est.f64'
        r = subprocess.run([b, str(feed), str(ef)], capture_output=True, text=True, timeout=1800)
        p = r.stdout.split()
        try: un, k = float(p[p.index('rmse') + 1]), int(p[p.index('frames') + 1])
        except Exception: un, k = float('nan'), 0
        gt = np.fromfile(feed / 'gt.f64').reshape(n, 7)[:, :3]
        est = np.fromfile(ef).reshape(n, -1)[:, :3] if ef.exists() else np.full((n, 3), np.nan)
    est = np.where(np.isfinite(est), est, 0.0)        # failed frames: zero-filled like the harness
    sim, s = sim3_ate(est, gt)
    path = float(np.sum(np.linalg.norm(np.diff(gt, axis=0), axis=1)))
    row = dict(unaligned=un, sim3=sim, scale=s, frames=k, n=n, path=path, speed=path / (n / 20), drift_per_m=float(np.linalg.norm(est[-1] - gt[-1]) / max(path, 1e-6)))
    key.parent.mkdir(parents=True, exist_ok=True); key.write_text(json.dumps(row)); return row


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('bin'); ap.add_argument('--sets', nargs='+', required=True)
    ap.add_argument('--workers', type=int, default=4); ap.add_argument('--per-flight', action='store_true'); a = ap.parse_args()
    h = hashlib.sha1(Path(a.bin).read_bytes()).hexdigest()[:16]
    for s in a.sets:
        fl = sorted(d for d in (FEEDS / s).iterdir() if (d / 'frames.g8').exists())
        with ThreadPoolExecutor(a.workers) as pool: rows = list(pool.map(lambda f: run(a.bin, h, f), fl))
        v = np.array([r['sim3'] for r in rows]); u = np.array([r['unaligned'] for r in rows])
        inc = sum(r['frames'] < r['n'] for r in rows)
        print(f'{s:22s} n={len(fl):2d}  sim3 mean {v.mean():.3f} median {np.median(v):.3f}  unaligned mean {u.mean():.3f} median {np.median(u):.3f}  incomplete {inc}  '
              f'mean len {np.mean([r["n"] for r in rows]) / 20:.0f} s  speed {np.mean([r["speed"] for r in rows]):.2f} m/s')
        if a.per_flight:
            for f, r in zip(fl, rows):
                print(f'    {f.name:34s} sim3 {r["sim3"]:7.3f}  unal {r["unaligned"]:7.3f}  scale {r["scale"]:.2f}  {r["n"]} fr  {r["path"]:.0f} m  {r["speed"]:.2f} m/s  drift/m {r["drift_per_m"]:.3f}  frames {r["frames"]}')
