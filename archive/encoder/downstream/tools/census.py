"""census.py [--sets ...]: where does the reference lose accuracy?  Runs bin/host_venc_ref per flight with ENC_TLOG (member 0) and saves
the estimate; per frame: live OK tracks (member 0, MAX_FEATS 32), LK failures, GT speed, and the growth of the position error.
Reports per set: share of frames in a 'drought' (< 12 OK tracks) or 'fast' (speed > 1.5 m/s), and the share of total error GROWTH
(sum of positive increments of |err| over 1 s windows) that falls in those frames. If droughts/fast bursts carry little of the error
growth, extra flow tracks there (uses a, b) cannot pay much. Output census/<set>__<flight>.json + table."""
import argparse, json, os, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
assert tuple(int(v) for v in np.__version__.split(".")[:2]) >= (2, 3)
D = Path(__file__).resolve().parents[1]; FEEDS = Path(f'/tmp/learned-{os.getuid()}/feeds')
SETS = ['s3-dev', 's3-warehouse-dev', 's3-forest-dev', 'train-hard', 'yaw-dev', 'real2-dev']

def one(feed):
    out = D / 'census' / f'{feed.parent.name}__{feed.name}.json'
    if out.exists(): return json.loads(out.read_text())
    n = int((feed / 'shape.txt').read_text().split()[0])
    with tempfile.TemporaryDirectory(dir=D / 'census') as td:
        tl = Path(td) / 't'; ef = Path(td) / 'est.f64'
        subprocess.run([str(D / 'bin/host_venc_ref'), str(feed), str(ef)], env=dict(os.environ, ENC_TLOG=str(tl)), capture_output=True, timeout=3600)
        ok = np.zeros(n); fail = np.zeros(n)
        p = Path(str(tl) + '.0')
        if p.exists():
            a = np.loadtxt(p, usecols=(1, 11), dtype=np.int64, ndmin=2)
            a = a[(a[:, 0] >= 0) & (a[:, 0] < n)]
            np.add.at(ok, a[a[:, 1] == 1, 0], 1); np.add.at(fail, a[a[:, 1] == 0, 0], 1)
        est = np.fromfile(ef).reshape(n, -1)[:, :3]
    gt = np.fromfile(feed / 'gt.f64').reshape(n, 7)[:, :3]
    est = np.where(np.isfinite(est), est, 0)
    err = np.linalg.norm(est - gt, axis=1)
    sp = np.r_[0, np.linalg.norm(np.diff(gt, axis=0), axis=1) * 20]
    sp = np.convolve(sp, np.ones(5) / 5, 'same')
    W = 20; grow = np.zeros(n); g = np.maximum(0, err[W:] - err[:-W]) / W; grow[W:] = g   # per-frame share of 1 s error growth
    okm = np.convolve(ok, np.ones(5) / 5, 'same')
    dr = okm < 12; fa = sp > 1.5
    r = dict(n=n, unal=float(np.sqrt(np.mean(err ** 2))), drought=float(dr.mean()), fast=float(fa.mean()),
             grow_drought=float(grow[dr].sum() / max(grow.sum(), 1e-9)), grow_fast=float(grow[fa].sum() / max(grow.sum(), 1e-9)),
             ok_med=float(np.median(ok)), fail_rate=float(fail.sum() / max(1, ok.sum() + fail.sum())),
             corr_ok_grow=float(np.corrcoef(okm[W:], grow[W:])[0, 1]) if grow[W:].std() > 0 else 0.0)
    out.write_text(json.dumps(r)); return r

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--sets', nargs='+', default=SETS); a = ap.parse_args()
    fl = [d for s in a.sets for d in sorted((FEEDS / s).iterdir()) if (d / 'frames.g8').exists()]
    with ThreadPoolExecutor(12) as p: rows = list(p.map(one, fl))
    print(f"{'set':18s} n   unal   OK-tracks med  LK-fail  drought(<12)  err-growth in drought   fast(>1.5m/s)  err-growth in fast   corr(tracks,growth)")
    for s in a.sets:
        R = [r for f, r in zip(fl, rows) if f.parent.name == s]
        m = lambda k: np.mean([r[k] for r in R])
        print(f"{s:18s} {len(R):2d}  {m('unal'):.3f}   {m('ok_med'):5.1f}      {100*m('fail_rate'):4.1f} %    {100*m('drought'):5.1f} %        {100*m('grow_drought'):5.1f} %            {100*m('fast'):5.1f} %        {100*m('grow_fast'):5.1f} %          {m('corr_ok_grow'):+.2f}")
