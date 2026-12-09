"""IMU-only variants of a clean feed to explain the sensor-layer IMU effect (frames hardlinked):
    python imu_var.py SRC_FEED DST_FEED MODE   MODE: vibacc | vibgyr | accwhite | accwhite_lo (0.3 m/s^2 rms) | vibacc_dc"""
import sys, os, json, shutil
from pathlib import Path
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import sensor7 as s7
src, dst, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
imu = np.fromfile(src / 'imu.f64').reshape(-1, 7); t = imu[:, 0]; acc = imu[:, 1:4].copy(); gyr = imu[:, 4:7].copy()
va, vg, P = s7.vibration(t, acc, s7.rng_for(7, src.name, 'vib'))       # same draw as the sensor layer (seed 7)
r = np.random.default_rng(abs(hash(src.name)) % 2**32)
if mode == 'vibacc': acc += va
elif mode == 'vibgyr': gyr += vg
elif mode == 'accwhite': acc += r.normal(size=acc.shape) * P['acc_rms'] / np.sqrt(3)
elif mode == 'accwhite_lo': acc += r.normal(size=acc.shape) * 0.3 / np.sqrt(3)
else: raise SystemExit('mode?')
tmp = dst.with_name(dst.name + '.tmp'); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
for f in ('gt.f64', 'frame_times.f64', 'config.json', 'shape.txt'): shutil.copy(src / f, tmp / f)
os.link(src / 'frames.g8', tmp / 'frames.g8')
np.ascontiguousarray(np.column_stack([t, acc, gyr]), dtype='<f8').tofile(tmp / 'imu.f64')
(tmp / 'imu_var.json').write_text(json.dumps(dict(mode=mode, **P))); tmp.rename(dst)
