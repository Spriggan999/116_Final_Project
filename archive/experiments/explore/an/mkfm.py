"""mkfm.py MODE SET N : modified feed copies in /tmp/ex-94445/fm/MODE/SET/flight (frames symlinked).
MODE latb: accel x,y := fitted ba x,y (lateral zero + true-ish bias); latn: accel x,y := ba + fresh noise 0.28 (control); clean: OR clean + ba,bg"""
import sys, json, os, numpy as np
from pathlib import Path
FE = Path('/tmp/learned-94445/feeds'); OR = Path('/tmp/or2-94445/imu')
mode, s, N = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 999; rng = np.random.default_rng(1)
for f in sorted((FE / s).iterdir())[:N]:
    js = OR / f'{s}__{f.name}.json'
    if not js.exists(): continue
    side = json.loads(js.read_text()); ba = np.array(side['ba'])
    o = Path('/tmp/ex-94445/fm') / mode / s / f.name; o.mkdir(parents=True, exist_ok=True)
    for x in f.iterdir():
        if x.name != 'imu.f64' and not (o / x.name).exists(): os.symlink(x, o / x.name)
    imu = np.fromfile(f / 'imu.f64').reshape(-1, 7).copy()
    if mode == 'latb': imu[:, 1:3] = ba[:2]
    elif mode == 'latb40': m = imu[:, 0] > imu[0, 0] + 2.0; imu[m, 1:3] = ba[:2]
    elif mode in ('aclean', 'gclean'):
        cl = np.fromfile(OR / f'{s}__{f.name}.imu').reshape(-1, 7); bg = np.array(side['bg'])
        if mode == 'aclean': imu[:, 1:4] = cl[:, 1:4] + ba
        else: imu[:, 4:7] = cl[:, 4:7] + bg
    elif mode == 'latn': imu[:, 1:3] = ba[:2] + 0.28 * rng.standard_normal((len(imu), 2))
    imu.tofile(o / 'imu.f64')
