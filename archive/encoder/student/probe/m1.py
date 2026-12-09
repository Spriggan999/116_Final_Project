import sys, numpy as np
from viobench.tools.runner.sandbox import Sandbox, Limits
from viobench.tools.abi.config import default_guest_config
def fuel(wasm, op, reps):
    sb = Sandbox(wasm, limits=Limits()); w, h = sb.resolution; sb.init(default_guest_config(width=w, height=h))
    frame = np.zeros((h, w, 3), np.uint8); imu = np.zeros((10, 7)); imu[:, 0] = np.arange(1, 11) * 0.005; imu[0, 1] = op; imu[0, 2] = reps
    r = sb.step(0.05, frame, imu); return r.fuel, r.pose[0]
for wasm in sys.argv[1:]:
    try:
        for op in (0, 1, 2):
            f1, c1 = fuel(wasm, op, 1); f2, c2 = fuel(wasm, op, 2)
            print(wasm, 'op', op, 'fuel1', f1, 'fuel2', f2, 'per MAC', (f2 - f1) / 4096, 'chk', c2)
    except Exception as e: print(wasm, 'ERR', str(e)[:300])
