"""v7 camera for viobench simulate() (real3): global shutter, exposure log-uniform 2..20 ms per episode (real cameras under
sRGB 8-bit. Sensor noise, auto-exposure gain and the rest are added afterwards by sensor7.py on the feed."""
import numpy as np


def v7_camera(rng, imu_rate_hz):
    exposure = float(np.exp(rng.uniform(np.log(0.002), np.log(0.020))))
    k = max(1, int(round(exposure * imu_rate_hz)))

    def develop(renders, r):
        lin = np.power(np.clip(renders, 0.0, 1.0), 2.2).mean(0)
        return np.clip(np.rint(np.power(lin, 1 / 2.2) * 255.0), 0, 255).astype(np.uint8)
    return k, develop, {"exposure_sampled_seconds": exposure}
