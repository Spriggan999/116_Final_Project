"""imunoise.py SET... : measured vs clean (GT-synth) IMU: per-sample white noise (gyro from frame-mean residuals),
bias drift structure D(L)=mean((b(t+L)-b(t))^2) of 1-s block means, per axis averaged."""
import sys, json, numpy as np
from pathlib import Path
FE = Path('/tmp/learned-94445/feeds'); OR = Path('/tmp/or2-94445/imu')
for s in sys.argv[1:]:
    G = {L: [] for L in (2, 5, 10, 20, 40)}; A = {L: [] for L in (2, 5, 10, 20, 40)}; wg = []; wa = []; bg0 = []; ba0 = []
    for f in sorted((FE / s).iterdir()):
        c = OR / f'{s}__{f.name}.imu'
        if not c.exists(): continue
        imu = np.fromfile(f / 'imu.f64').reshape(-1, 7); cl = np.fromfile(c).reshape(-1, 7)
        r = imu[:, 1:] - cl[:, 1:]; n = len(r) // 10 * 10
        rf = r[:n].reshape(-1, 10, 6).mean(1)          # frame means (gyro clean is piecewise const per frame)
        rf = rf[30:]                                   # skip start
        # white: frame-to-frame diff of frame means -> 2 sigma^2/10
        d = np.diff(rf, axis=0); wg.append(np.sqrt((d[:, 3:] ** 2).mean() / 2 * 10)); wa.append(np.sqrt((d[:, :3] ** 2).mean() / 2 * 10))
        nb = len(rf) // 20; b = rf[:nb * 20].reshape(nb, 20, 6).mean(1)   # 1-s blocks
        bg0.append(np.abs(b[:, 3:].mean(0))); ba0.append(np.abs(b[:, :3].mean(0)))
        for L in G:
            if nb > L: dd = b[L:] - b[:-L]; G[L].append((dd[:, 3:] ** 2).mean()); A[L].append((dd[:, :3] ** 2).mean())
    print(f'{s}: n={len(wg)} white/sample gyro {np.median(wg):.4f} acc {np.median(wa):.4f} | |bg| {np.mean(bg0):.4f} |ba| {np.mean(ba0):.4f}')
    print('  gyro rms block diff vs lag(s): ' + ' '.join(f'{L}:{np.sqrt(np.mean(G[L])):.4f}' for L in G if G[L]))
    print('  acc  rms block diff vs lag(s): ' + ' '.join(f'{L}:{np.sqrt(np.mean(A[L])):.4f}' for L in A if A[L]))
