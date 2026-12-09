"""mrun.py BIN [BIN...] (--sims SET.. --phases P.. | --real SUITE.. --rphases P..) [--workers N]
Runs host binaries, keeps estimated positions (rows skip.., float64 n x 3) for offline fusion:
/dev/shm/proxy/mtraj/<bin>/<set>__<flight>__s<skip>.npy ; rmse/frames in the same name .txt"""
import argparse, os, subprocess, sys, numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, '/var/tmp/realism-94445/proxy/tools'); import ev9
OUT = Path('/dev/shm/proxy/mtraj'); SF = Path('/dev/shm/proxy/feeds'); BIN = Path('/tmp/learned-94445/bin')
def job(b, feed, skip):
    d = OUT / b; d.mkdir(parents=True, exist_ok=True); tag = f'{feed.parent.name}__{feed.name}__s{skip}'
    if (d / f'{tag}.txt').exists(): return
    tmp = Path(f'/dev/shm/proxy/tmp-{os.getpid()}-{b}-{tag}.f64')
    env = dict(os.environ); env['VR_SKIP'] = str(skip)
    r = subprocess.run([str(BIN / b), str(feed), str(tmp)], capture_output=True, text=True, env=env, timeout=3600)
    p = r.stdout.split()
    try: un = float(p[p.index('rmse') + 1]); fr = int(p[p.index('frames') + 1])
    except Exception: un, fr = float('nan'), 0
    if tmp.exists():
        e = np.fromfile(tmp).reshape(-1, 13); np.save(d / f'{tag}.npy', e[skip:max(fr, skip), :3].copy()); tmp.unlink()
    (d / f'{tag}.txt').write_text(f'{un} {fr}')
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('bins', nargs='+'); ap.add_argument('--sims', nargs='*', default=[])
    ap.add_argument('--phases', nargs='*', type=int, default=[0, 3, 7, 13]); ap.add_argument('--real', nargs='*', default=[])
    ap.add_argument('--rphases', nargs='*', type=int, default=[0, 50]); ap.add_argument('--workers', type=int, default=14); a = ap.parse_args()
    feeds = []
    for s in a.sims:
        for f in sorted((SF / s).iterdir()):
            if (f / 'frames.g8').exists(): feeds += [(f, ph) for ph in a.phases]
    for ph in a.rphases:
        ev9.PH = ph
        for su in a.real: feeds += [(j[2], j[3]) for j in ev9.suite(su)]
    feeds = list(dict.fromkeys(feeds))
    jobs = [(b, f, k) for f, k in feeds for b in a.bins]
    jobs.sort(key=lambda j: -int((j[1] / 'shape.txt').read_text().split()[0]))
    with ThreadPoolExecutor(a.workers) as pool: list(pool.map(lambda j: job(*j), jobs))
    print('done', len(jobs))
