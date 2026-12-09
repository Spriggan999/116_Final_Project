"""Per-feed data statistics (quirk check): brightness, exposure jumps, repeated frames, sharpness, IMU extremes, speed.
    python quirks.py FEED_DIR [...]"""
import sys, json
from pathlib import Path
import numpy as np, cv2
for d in map(Path, sys.argv[1:]):
    n, h, w, c, m = (int(x) for x in (d / 'shape.txt').read_text().split())
    fr = np.memmap(d / 'frames.g8', dtype=np.uint8, mode='r', shape=(n, h, w))
    idx = np.arange(n)
    mean = np.array([fr[k, ::4, ::4].mean() for k in idx])
    dm = np.abs(np.diff(mean))
    same = int(sum(np.array_equal(fr[k], fr[k + 1]) for k in range(n - 1)))
    sharp = np.median([cv2.Laplacian(np.asarray(fr[k]), cv2.CV_32F).var() for k in idx[::10]])
    dark = float(np.mean(mean < 40)); sat = float(np.mean([np.mean(fr[k] >= 250) for k in idx[::10]]))
    imu = np.fromfile(d / 'imu.f64').reshape(-1, 7); gt = np.fromfile(d / 'gt.f64').reshape(n, 7)
    sp = np.linalg.norm(np.diff(gt[:, :3], axis=0), axis=1) * 20
    an = np.linalg.norm(imu[:, 1:4], axis=1)
    cfg = json.loads((d / 'config.json').read_text())
    print(f'{d.name:30s} {n / 20:5.0f}s bright {mean.mean():5.1f} (p5 {np.percentile(mean, 5):5.1f} p95 {np.percentile(mean, 95):5.1f}) '
          f'jumps>8 {int(np.sum(dm > 8)):3d} max {dm.max():5.1f} | repeated {same:3d} | sharp {sharp:6.0f} | dark {dark:.2f} clip {sat:.3f} | '
          f'|a| max {an.max():5.1f} |w| max {np.abs(imu[:, 4:7]).max():5.2f} | speed mean {sp.mean():.2f} p95 {np.percentile(sp, 95):.2f} | f {cfg["fx"]:.0f} cx {cfg["cx"]:.0f} cy {cfg["cy"]:.0f}', flush=True)
