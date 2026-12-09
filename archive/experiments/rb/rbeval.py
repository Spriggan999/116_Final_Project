"""rbeval.py BIN [BIN ...] --sets S.. [--env K=V ...] [--per] : stress host replay; mean / max ATE per set; cached."""
import argparse, hashlib, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
FEEDS = Path('/tmp/learned-94445/feeds'); CACHE = Path('/var/tmp/rb-94445/cache')
GROUPS = {'s3': ['s3-dev', 's3-test', 's3-warehouse-dev', 's3-warehouse-test', 's3-forest-dev', 's3-forest-test'],
          's3dev': ['s3-dev', 's3-warehouse-dev', 's3-forest-dev'], 's3test': ['s3-test', 's3-warehouse-test', 's3-forest-test'],
          'st2': ['agile-hard-test', 'agile-xfast-test', 'fresh-hard', 'fresh-xfast', 'heldout', 'test2-hard', 'test2-xfast'],
          'st2dev': ['agile-hard-dev', 'agile-xfast-dev', 'normal-dev']}
def run(b, h, tag, f, env):
    k = CACHE / (h + tag) / (f.parent.name + '__' + f.name + '.json')
    if k.exists(): return json.loads(k.read_text())
    r = subprocess.run([b, str(f)], capture_output=True, text=True, env=env, timeout=900)
    try:
        p = r.stdout.split(); row = dict(rmse=float(p[p.index('rmse') + 1]), frames=int(p[p.index('frames') + 1]))
        if 'maxerr' in p: row['maxerr'] = float(p[p.index('maxerr') + 1])
    except Exception: row = dict(rmse=float('nan'), frames=0)
    k.parent.mkdir(parents=True, exist_ok=True); k.write_text(json.dumps(row)); return row
ap = argparse.ArgumentParser(); ap.add_argument('bins', nargs='+'); ap.add_argument('--sets', nargs='+', default=['s3dev'])
ap.add_argument('--env', nargs='*', default=[]); ap.add_argument('--per', action='store_true'); ap.add_argument('--workers', type=int, default=6)
ap.add_argument('--worst', type=int, default=0)
a = ap.parse_args()
env = dict(os.environ); tag = ''
for kv in a.env: k, v = kv.split('=', 1); env[k] = v; tag += '_' + k + v
sets = [s for n in a.sets for s in GROUPS.get(n, [n])]
fl = {s: sorted(d for d in (FEEDS / s).iterdir() if (d / 'frames.g8').exists()) for s in sets}
allf = [f for s in sets for f in fl[s]]
res = {}
for b in a.bins:
    h = hashlib.sha1(Path(b).read_bytes()).hexdigest()[:16]
    with ThreadPoolExecutor(a.workers) as pool: res[b] = list(pool.map(lambda f: run(b, h, tag, f, env), allf))
names = [Path(b).name.replace('host_st_', '').replace('host_ll_', '') for b in a.bins]
print('env', tag or '-', ' | '.join(names))
i = 0
for s in sets:
    n = len(fl[s]); line = f'{s:20s} n={n:3d}'
    for b in a.bins:
        v = np.array([r['rmse'] for r in res[b][i:i + n]]); line += f' | {v.mean():8.3f} max {v.max():8.2f}'
    print(line)
    if a.per:
        for j, f in enumerate(fl[s]): print('   ', f'{f.name:34s}', ' '.join(f'{res[b][i + j]["rmse"]:8.3f}' for b in a.bins))
    i += n
line = f'{"ALL":20s} n={len(allf):3d}'
for b in a.bins:
    v = np.array([r['rmse'] for r in res[b]]); line += f' | {v.mean():8.3f} max {v.max():8.2f}'
print(line)
if a.worst:
    v0 = np.array([r['rmse'] for r in res[a.bins[0]]]); o = np.argsort(-v0)[:a.worst]
    for j in o: print('  worst', allf[j].parent.name, allf[j].name, ' '.join(f'{res[b][j]["rmse"]:8.3f}' for b in a.bins))
