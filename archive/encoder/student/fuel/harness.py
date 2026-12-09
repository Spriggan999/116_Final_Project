"""Run kernel cases of a bench wasm in the OFFICIAL viobench sandbox (fuel per step) and exchange buffers with it."""
import os
os.environ.setdefault('XDG_CACHE_HOME', '/var/tmp/realism-94445/enc/cache')
import numpy as np
assert tuple(int(v) for v in np.__version__.split(".")[:2]) >= (2, 3), "use tools/env.sh: numpy < 2.3 corrupts large arrays here"
from viobench.tools.runner.sandbox import Sandbox, Limits
from viobench.tools.abi.config import default_guest_config


class Bench:
    def __init__(self, wasm):
        self.sb = Sandbox(wasm, limits=Limits()); w, h = self.sb.resolution; self.sb.init(default_guest_config(width=w, height=h))
        ex = self.sb.instance.exports(self.sb.store)
        self.pin = ex['dbg_in'](self.sb.store); self.pout = ex['dbg_out'](self.sb.store)
        self.frame = np.zeros((h, w, 3), np.uint8); self.k = 0

    def run(self, case, rows, frame=None):
        """-> fuel of the step that ran `rows` rows of `case` (case 0: empty step)"""
        self.k += 1
        imu = np.zeros((10, 7)); imu[:, 0] = (self.k - 1) * 0.05 + np.arange(1, 11) * 0.005
        imu[0, 1] = case; imu[0, 2] = rows; imu[0, 3] = 12345.0
        return self.sb.step(self.k * 0.05, self.frame if frame is None else frame, imu).fuel

    def write(self, arr, offset=0):
        b = np.ascontiguousarray(arr).tobytes(); self.sb.memory.write(self.sb.store, b, self.pin + offset)

    def read(self, dtype, count):
        n = np.dtype(dtype).itemsize * count
        return np.frombuffer(bytes(self.sb.memory.read(self.sb.store, self.pout, self.pout + n)), dtype).copy()
