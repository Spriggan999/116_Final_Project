"""Paired evaluation with start-offset augmentation.
  ev.py REF CAND [CAND...] --suite rdev|rtest|sim|uzh [--workers 3] [--per]
Suites:
  rdev : real2-dev 5 recordings x starts {0,200,400,600,800,...} (each start <= n-400) + euroc-mh 9 x {0,300}
  rtest: real2-test 6 recordings x same starts (HELD OUT: report only).
  sim  : s3-dev, s3-warehouse-dev, s3-forest-dev, train-hard, yaw-dev (start 0).
Unaligned RMSE as host_run prints it (gt rebased at the start frame)."""
import sys, os, json, hashlib, subprocess, argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
FEEDS = Path('/tmp/learned-94445/feeds'); EST = Path('/var/tmp/realism-94445/longdrift/est')
EMH = Path('/var/tmp/realism-94445/real/feeds/euroc-mh')


PH = int(os.environ.get('RF_PHASE', '0'))   # replicate phase: shifts every start by PH frames (start 0 -> PH too)
def starts(feed, step=200, rest=400):
    n = int((feed / 'shape.txt').read_text().split()[0])
    return [s + PH for s in range(0, n, step) if (s == 0 or s <= n - rest) and s + PH <= n - 200]


def suite(name):
    jobs = []   # (group, recording, feed, skip)
    if name in ('rdev', 'rtest'):
        sets = ['real2-dev'] if name == 'rdev' else ['real2-test']
        for s in sets:
            for f in sorted((FEEDS / s).iterdir()):
                for k in starts(f): jobs.append(('real', f.name, f, k))
        if name == 'rdev':
            for f in sorted(EMH.iterdir()):
                if (f / 'frames.g8').exists():
                    for k in (0, 300): jobs.append(('emh', f.name, f, k))
    elif name in ('rdev2', 'rtest2', 'rsel2'):   # denser starts, grouped by moving (GT speed > 0.3 m/s at the start) vs static start
        sets = {'rdev2': [FEEDS / 'real2-dev', EMH], 'rtest2': [FEEDS / 'real2-test'], 'rsel2': [Path('/var/tmp/realism-94445/realfix/feeds/m3x')]}[name]
        for S in sets:
            for f in sorted(S.iterdir()):
                if not (f / 'frames.g8').exists(): continue
                n = int((f / 'shape.txt').read_text().split()[0]); gt = np.fromfile(f / 'gt.f64').reshape(n, 7)
                for k in starts(f, 100, 300):
                    v = np.linalg.norm(gt[k + 2, :3] - gt[k, :3]) / 0.1
                    jobs.append(('mov' if v > 0.3 else 'sta', f.name, f, k))
    elif name == 'long':   # long (>= 90 s) dev flights, one run each from frame PH (RF_PHASE)
        M3X = Path('/var/tmp/realism-94445/realfix/feeds/m3x'); LM = Path('/tmp/ld-94445/longmh'); R2 = FEEDS / 'real2-dev'
        L = [('euroc', R2 / 'euroc-V1_01_easy-00'), ('euroc', R2 / 'euroc-V1_03_difficult-00'), ('m3ed', R2 / 'm3ed-forest_into_forest_1-00')]
        L += [('m3ed', M3X / x) for x in ['m3ed-forest_into_forest_4-00', 'm3ed-forest_into_forest_4-01', 'm3ed-forest_road_1-00', 'm3ed-forest_road_2-00', 'm3ed-outdoor_day_penno_trees-00']]
        L += [('euroc', LM / x) for x in ['euroc-mh01a', 'euroc-mh01b', 'euroc-mh02', 'euroc-mh03']]
        for g, f in L: jobs.append((g, f.name, f, PH))
    elif name == 'simk':
        for s in ['s3-dev', 's3-warehouse-dev', 's3-forest-dev', 's3-forest-dev2']:
            for f in sorted((FEEDS / s).iterdir()):
                if (f / 'frames.g8').exists(): jobs.append((s, f.name, f, 0))
    elif name == 'sim':
        for s in ['s3-dev', 's3-warehouse-dev', 's3-forest-dev', 'train-hard', 'yaw-dev']:
            for f in sorted((FEEDS / s).iterdir()):
                if (f / 'frames.g8').exists(): jobs.append((s, f.name, f, 0))
    elif name == 'uzh':
        for f in sorted((FEEDS / 'real-uzh-dev').iterdir()): jobs.append(('uzh', f.name, f, 0))
    return jobs


def run(b, h, feed, skip):
    d = EST / h; d.mkdir(parents=True, exist_ok=True)
    tag = f'{feed.parent.name}__{feed.name}' + (f'__s{skip}' if skip else '')
    jf = d / f'{tag}.json'
    if jf.exists(): return json.loads(jf.read_text())['unaligned']
    env = dict(os.environ); env['VR_SKIP'] = str(skip)
    ef = d / f'{tag}.f64'
    r = subprocess.run([b, str(feed), str(ef)], capture_output=True, text=True, env=env, timeout=3600)
    p = r.stdout.split()
    try: un = float(p[p.index('rmse') + 1]); fr = int(p[p.index('frames') + 1])
    except Exception: un, fr = float('nan'), 0
    n = int((feed / 'shape.txt').read_text().split()[0])
    if fr < n: un = float('nan') if not np.isfinite(un) else un
    jf.write_text(json.dumps(dict(unaligned=un, frames=fr, n=n)))
    if os.environ.get('EV_KEEP') != '1' and ef.exists(): ef.unlink()
    return un


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('bins', nargs='+'); ap.add_argument('--suite', default='rdev')
    ap.add_argument('--workers', type=int, default=3); ap.add_argument('--per', action='store_true'); a = ap.parse_args()
    bins = [str(Path(b) if '/' in b else Path('/tmp/learned-94445/bin') / b) for b in a.bins]
    hs = [hashlib.sha1(Path(b).read_bytes()).hexdigest()[:12] + os.environ.get('EV_TAG', '') for b in bins]
    jobs = suite(a.suite)
    allj = [(b, h, j) for b, h in zip(bins, hs) for j in jobs]
    with ThreadPoolExecutor(a.workers) as pool: res = list(pool.map(lambda x: run(x[0], x[1], x[2][2], x[2][3]), allj))
    R = np.array(res).reshape(len(bins), len(jobs))
    groups = sorted(set(j[0] for j in jobs))
    # per-recording means
    recs = sorted(set((j[0], j[1]) for j in jobs))
    M = np.array([[np.mean([R[i, k] for k, j in enumerate(jobs) if (j[0], j[1]) == r]) for r in recs] for i in range(len(bins))])
    names = [Path(b).name.replace('sf_', '').replace('host_', '') for b in bins]
    print(f'suite {a.suite}: {len(jobs)} runs, {len(recs)} recordings')
    for g in groups + ['ALL']:
        idx = [i for i, r in enumerate(recs) if g == 'ALL' or r[0] == g]
        line = f'  {g:18s} n={len(idx):2d} ref {M[0, idx].mean():.3f}'
        for i in range(1, len(bins)):
            d = M[i, idx] - M[0, idx]; se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0
            line += f' | {names[i]} {M[i, idx].mean():.3f} {100 * d.mean() / M[0, idx].mean():+.1f}% (se {100 * se / M[0, idx].mean():.1f}) {int((d < 0).sum())}/{len(d)}'
        print(line)
    if a.per:
        for ri, r in enumerate(recs):
            print(f'    {r[0]:6s} {r[1][:36]:36s} ' + ' '.join(f'{M[i, ri]:7.3f}' for i in range(len(bins))))
