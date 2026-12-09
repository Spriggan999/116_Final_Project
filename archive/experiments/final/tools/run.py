"""run.py BIN TAG --suite sims|rsel2|rdev2 --phase P [--workers N]
Runs host BIN (single member) on the suite; stores float32 positions (frames skip..n-1, NaN after failure) in
/tmp/fin-94445/traj/TAG/<set>__<flight>__s<skip>.npy.  sims: skip = phase (rep.py convention); real: ev.py starts with RF_PHASE=phase."""
import argparse, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
FEEDS = Path('/tmp/learned-94445/feeds'); T = Path('/tmp/fin-94445/traj')
SIMS = 's3-dev s3-warehouse-dev s3-forest-dev s3-warehouse-dev2 s3-forest-dev2 yaw-dev train-hard train-med r3-v7f-dev r3-v8f-dev'.split()

def jobs(suite, phase):
    if suite == 'sims':
        return [(s, f, phase) for s in SIMS for f in sorted((FEEDS / s).iterdir()) if (f / 'frames.g8').exists()]
    os.environ['RF_PHASE'] = str(phase); sys.path.insert(0, '/var/tmp/realism-94445/startfix/tools'); import ev
    return [(f.parent.name, f, k) for g, r, f, k in ev.suite(suite)]

def run(b, d, s, f, k):
    o = d / f'{s}__{f.name}__s{k}.npy'
    if o.exists(): return
    tmp = Path(f'/tmp/fin-94445/tmp-{os.getpid()}-{d.name}-{f.name}-{k}.f64')
    env = dict(os.environ); env['VR_SKIP'] = str(k)
    subprocess.run([b, str(f), str(tmp)], capture_output=True, env=env, timeout=3600)
    n = int((f / 'shape.txt').read_text().split()[0])
    e = np.fromfile(tmp, dtype=np.float64).reshape(n, -1) if tmp.exists() else np.full((n, 13), np.nan)
    tmp.unlink(missing_ok=True)
    t2 = o.parent / (o.stem + '.part.npy'); np.save(t2, e[k:, :3].astype(np.float32)); t2.rename(o)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('bin'); ap.add_argument('tag'); ap.add_argument('--suite', default='sims')
    ap.add_argument('--phase', type=int, default=0); ap.add_argument('--workers', type=int, default=8); a = ap.parse_args()
    b = a.bin if '/' in a.bin else f'/tmp/learned-94445/bin/{a.bin}'
    d = T / a.tag; d.mkdir(parents=True, exist_ok=True)
    J = jobs(a.suite, a.phase); J.sort(key=lambda j: -int((j[1] / 'shape.txt').read_text().split()[0]))
    with ThreadPoolExecutor(a.workers) as p: list(p.map(lambda j: run(b, d, *j), J))
    print('done', a.tag, len(J))
