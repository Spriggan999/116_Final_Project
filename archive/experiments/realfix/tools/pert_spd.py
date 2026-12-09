"""pert_spd.py BIN ENVSPEC... : forest speed ratio (true speed >= 1 m/s bins) + unaligned under env perturbations, real2-dev M3ED forest (skip 0)."""
import sys, os, subprocess, numpy as np
from concurrent.futures import ThreadPoolExecutor
b = sys.argv[1]; FL = ['m3ed-forest_into_forest_1-00', 'm3ed-forest_into_forest_1-01']
def one(spec, fl):
    F = f'/tmp/learned-94445/feeds/real2-dev/{fl}'; env = dict(os.environ)
    for kv in spec.split(','):
        if kv: k, v = kv.split('='); env[k] = v
    ef = f'/tmp/realfix-ps-{abs(hash((spec, fl)))}.f64'
    r = subprocess.run([b, F, ef], capture_output=True, text=True, env=env).stdout.split(); un = float(r[r.index('rmse') + 1])
    n = int(open(F + '/shape.txt').read().split()[0]); g = np.fromfile(F + '/gt.f64').reshape(n, 7)[:, :3]; e = np.fromfile(ef).reshape(n, -1)[:, :3]; os.remove(ef)
    W = 20; dg = np.linalg.norm(g[W:] - g[:-W], axis=1); de = np.linalg.norm(e[W:] - e[:-W], axis=1); m = dg >= 1.0
    return un, de[m].sum(), dg[m].sum()
specs = sys.argv[2:]
with ThreadPoolExecutor(3) as p: res = list(p.map(lambda x: one(*x), [(s, f) for s in specs for f in FL]))
for i, s in enumerate(specs):
    r = res[2 * i:2 * i + 2]
    print(f'{s or "none":30s} ratio(>=1 m/s) {sum(x[1] for x in r) / sum(x[2] for x in r):.3f}  unal ' + ' '.join(f'{x[0]:.3f}' for x in r))
