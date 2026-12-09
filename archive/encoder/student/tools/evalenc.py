"""evalenc.py: host replay of an estimator twin on dev feed sets, optionally with a side file per flight, and paired comparison.

    $PY tools/evalenc.py run BIN --sets yaw-dev s3-dev ... [--side DIR] [--tag NAME] [--workers 12] [--dlog DIR]
    $PY tools/evalenc.py cmp REF_TAG TAG [TAG ...] [--sets ...]
Scored metric: mean UNALIGNED ATE (host_run's rmse; a failed flight counts the truth's distance from the origin). Results per
flight are cached in results/<tag>/<set>__<flight>.json (delete the folder to re-run). `cmp` prints, per set and pooled, the
paired difference tag - ref: mean, standard error (sd / sqrt(n)), relative change of the mean, wins.
"""
import argparse, json, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
assert tuple(int(v) for v in np.__version__.split(".")[:2]) >= (2, 3), "use tools/env.sh"
ROOT = Path(__file__).resolve().parents[1]; FEEDS = Path(f'/tmp/learned-{os.getuid()}/feeds'); RES = ROOT / 'results'
DEV = ['yaw-dev', 's3-dev', 's3-forest-dev', 's3-warehouse-dev', 'r3-v7b-dev', 'real2-dev']


def flights(s): return sorted(d for d in (FEEDS / s).iterdir() if (d / 'frames.g8').exists())


def run_one(binp, feed, tag, side, dlog, tlog=None):
    key = RES / tag / f'{feed.parent.name}__{feed.name}.json'
    if key.exists(): return json.loads(key.read_text())
    env = dict(os.environ)
    if side: env['ENC_SIDE'] = str(side)
    if dlog: Path(dlog, feed.parent.name).mkdir(parents=True, exist_ok=True); env['VINS_DLOG'] = str(Path(dlog, feed.parent.name, feed.name + '.dlog'))
    if tlog: Path(tlog, feed.parent.name).mkdir(parents=True, exist_ok=True); env['ENC_TLOG'] = str(Path(tlog, feed.parent.name, feed.name + '.tlog'))
    r = subprocess.run([binp, str(feed)], capture_output=True, text=True, timeout=3600, env=env)
    p = r.stdout.split()
    try: un, k = float(p[p.index('rmse') + 1]), int(p[p.index('frames') + 1])
    except Exception: un, k = float('nan'), 0
    n = int((feed / 'shape.txt').read_text().split()[0])
    row = dict(unaligned=un, frames=k, n=n, stderr=r.stderr[-300:])
    key.parent.mkdir(parents=True, exist_ok=True); key.write_text(json.dumps(row)); return row


def load(tag, sets):
    out = {}
    for s in sets:
        for f in flights(s):
            k = RES / tag / f'{s}__{f.name}.json'
            if k.exists(): out[(s, f.name)] = json.loads(k.read_text())['unaligned']
    return out


def cmp(ref, tags, sets):
    a = load(ref, sets)
    print(f"reference {ref}: " + "  ".join(f"{s} {np.mean([v for (ss, _), v in a.items() if ss == s]):.4f} (n={sum(1 for (ss, _) in a if ss == s)})" for s in sets) + f"  | pooled {np.mean(list(a.values())):.4f} (n={len(a)})")
    for t in tags:
        b = load(t, sets); keys = sorted(set(a) & set(b)); line = f"{t:28s}"
        for s in sets + ['POOLED']:
            ks = [k for k in keys if s == 'POOLED' or k[0] == s]
            if not ks: continue
            d = np.array([b[k] - a[k] for k in ks]); m = np.mean([a[k] for k in ks])
            se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float('nan')
            line += f"  {s}: {d.mean():+.4f} +- {se:.4f} ({100 * d.mean() / m:+.1f} %, {int((d < 0).sum())}/{len(d)} better)"
        print(line)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode'); ap.add_argument('args', nargs='+'); ap.add_argument('--sets', nargs='+', default=DEV)
    ap.add_argument('--side'); ap.add_argument('--tag'); ap.add_argument('--workers', type=int, default=12); ap.add_argument('--dlog'); ap.add_argument('--tlog'); a = ap.parse_args()
    if a.mode == 'run':
        binp = a.args[0]; tag = a.tag or Path(binp).name
        jobs = [f for s in a.sets for f in flights(s)]
        with ThreadPoolExecutor(a.workers) as pool: rows = list(pool.map(lambda f: run_one(binp, f, tag, a.side, a.dlog, a.tlog), jobs))
        for s in a.sets:
            u = np.array([r['unaligned'] for f, r in zip(jobs, rows) if f.parent.name == s]); inc = sum(r['frames'] < r['n'] for f, r in zip(jobs, rows) if f.parent.name == s)
            print(f"{tag:24s} {s:18s} n={len(u):2d} unaligned mean {u.mean():.4f} median {np.median(u):.4f} incomplete {inc}")
    else:
        cmp(a.args[0], a.args[1:], a.sets)
