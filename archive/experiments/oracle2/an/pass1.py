"""pass1.py BIN OUTDIR : skip-0 run of BIN with VINS_DLOG on all sim dev sets + real (real2-dev, euroc-mh, m3x); OUTDIR/<set>/<flight>.dlog.<m>"""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
FE = Path('/tmp/learned-94445/feeds')
SETS = ['s3-dev', 's3-warehouse-dev', 's3-forest-dev', 's3-warehouse-dev2', 's3-forest-dev2', 'yaw-dev', 'train-hard', 'train-med', 'r3-v7f-dev', 'r3-v8f-dev']
DIRS = [FE / s for s in SETS] + [FE / 'real2-dev', Path('/var/tmp/realism-94445/real/feeds/euroc-mh'), Path('/var/tmp/realism-94445/realfix/feeds/m3x')]
b, out = sys.argv[1], Path(sys.argv[2])
jobs = [f for d in DIRS for f in sorted(d.iterdir()) if (f / 'frames.g8').exists()]
def run(f):
    o = out / f.parent.name; o.mkdir(parents=True, exist_ok=True)
    if (o / f'{f.name}.dlog.4').exists(): return
    env = dict(os.environ); env['VINS_DLOG'] = str(o / f'{f.name}.dlog')
    subprocess.run([b, str(f)], env=env, capture_output=True, timeout=7200)
jobs.sort(key=lambda f: -int((f / 'shape.txt').read_text().split()[0]))
with ThreadPoolExecutor(5) as p: list(p.map(run, jobs))
print('done', len(jobs))
