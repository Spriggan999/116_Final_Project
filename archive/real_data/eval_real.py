"""Host replay of several models on a feed folder (e.g. the EuRoC real flights), per flight + mean.
    python eval_real.py FEED_DIR [BIN ...]       (BIN names in /tmp/learned-<uid>/bin)"""
import sys, os, json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, '/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/hosttools')
import hosteval as H
F = Path(sys.argv[1]); B = Path(f'/tmp/learned-{os.getuid()}/bin')
names = sys.argv[2:] or ['host_vfast_ad10hi20lo22', 'host_vfast_x155', 'host_vmini_m1s3a5', 'host_ll_sd5', 'host_msckf_s3tri', 'host_vins_s3tri']
flights = sorted(p for p in F.iterdir() if (p / 'frames.g8').exists())
env = dict(os.environ); res = {}
for n in names:
    b = B / n; h = H.sha(b)
    with ThreadPoolExecutor(16) as pool:
        res[n] = np.array([r['rmse'] for r in pool.map(lambda f: H.run(b, h, f, env), flights)])
w = max(len(f.name) for f in flights)
print(' ' * w, ' '.join(f'{n.replace("host_", "")[:14]:>14s}' for n in names))
for i, f in enumerate(flights):
    print(f'{f.name:{w}s}', ' '.join(f'{res[n][i]:14.3f}' for n in names))
print(f'{"mean":{w}s}', ' '.join(f'{np.nanmean(res[n]):14.3f}' for n in names))
print(f'{"median":{w}s}', ' '.join(f'{np.nanmedian(res[n]):14.3f}' for n in names))
