"""enc/tools/conv_real.py (encdata): real2 DEV feeds (single-channel 320x240 grey, 20 Hz) -> unlabelled clip shards.
usage: conv_real.py [--period 5]     (reads /var/tmp/realism-94445/real2/feeds/sets/real2-dev ONLY; never the test sets)
Each clip: 5 consecutive frames, grey PNG, intrinsics from the feed config, pose T_c0_ck from the feed's ground truth
(EuRoC: Vicon; M3ED: Faster-LIO pseudo ground truth). No dense labels; gravity unknown."""
import sys, json, argparse
from pathlib import Path
import numpy as np
sys.path.insert(0, '/var/tmp/realism-94445/enc/lib')
import shardio as S
ap = argparse.ArgumentParser(); ap.add_argument('--period', type=int, default=5); a = ap.parse_args()
SRC = Path('/var/tmp/realism-94445/real2/feeds/sets/real2-dev'); OUT = Path('/var/tmp/realism-94445/enc/data/shards/real')


def q2R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


for ep in sorted(SRC.iterdir()):
    n, h, w, c, rows = (int(v) for v in (ep / 'shape.txt').read_text().split())
    cfg = json.loads((ep / 'config.json').read_text())
    fr = np.memmap(ep / 'frames.g8', dtype=np.uint8, mode='r', shape=(n, h, w))
    gt = np.fromfile(ep / 'gt.f64').reshape(n, -1)
    t = np.fromfile(ep / 'frame_times.f64')
    assert gt.shape[1] == 7, gt.shape
    dt = float(np.median(np.diff(t)))
    src = 'real_' + ep.name.split('-')[0]
    wtr = S.ShardWriter(OUT / src, f'{src}-{ep.name}', 128)
    K = [cfg['fx'], cfg['fy'], cfg['cx'], cfg['cy']]
    nclips = 0
    for f0 in range(0, n - 5, a.period):
        T = []
        for k in range(f0, f0 + 5):
            M = np.eye(4); M[:3, :3] = q2R(gt[k, 3:7]); M[:3, 3] = gt[k, :3]; T.append(M)
        ok = bool(np.isfinite(gt[f0:f0 + 5]).all())
        dup = int(sum(np.array_equal(fr[k], fr[k + 1]) for k in range(f0, f0 + 4)))
        rec = dict(source=src, domain='real', env=('forest' if 'forest' in ep.name else 'room'), scene=ep.name, flight=ep.name, frame0=f0, n=5, size=[w, h],
                   K=[K] * 5, dt=dt, fov=float(np.degrees(2 * np.arctan(w / 2 / cfg['fx']))),
                   T_w_c=[[float(v) for v in M[:3].ravel()] for M in T] if ok else None, gravity=None,
                   avail=dict(depth=0, normals=0, flow=0, fstat=0, sem=0, inst=0, pose=int(ok), gravity=0, metric=int(ok)), grey=1, static=0,
                   stats=dict(dup_frames=dup, step_m=float(np.linalg.norm(gt[f0 + 1, :3] - gt[f0, :3])) if ok else 0.0))
        wtr.add(rec, dict(rgb=[np.ascontiguousarray(fr[k]) for k in range(f0, f0 + 5)]))
        nclips += 1
    wtr.close()
    print(ep.name, n, 'frames ->', nclips, 'clips; dt', dt, 'fov', rec['fov'])
