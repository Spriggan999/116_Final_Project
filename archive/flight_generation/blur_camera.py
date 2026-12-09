"""camera for viobench simulate(): exposure U(0, 50 ms) per episode (>= one 5 ms render),
motion blur = mean of the sub-frame renders in linear light, then sRGB 8-bit."""
import numpy as np


def blur_camera(rng, imu_rate_hz):
    exposure = float(rng.uniform(0.0, 0.05))
    k = max(1, int(round(exposure * imu_rate_hz)))

    def develop(renders, r):
        lin = np.power(np.clip(renders, 0.0, 1.0), 2.2).mean(0)
        return np.clip(np.rint(np.power(lin, 1 / 2.2) * 255.0), 0, 255).astype(np.uint8)
    return k, develop, {"exposure_sampled_seconds": exposure}
