"""More realistic camera for viobench simulate(). Per episode (all random, fixed per flight):

  rolling      row readout time U(10, 30 ms) (top row first); each row integrates its own time window of renders
  auto-exp.    signal = render x exposure / 20 ms; gain follows the scene to a mid-grey target (time constant
               U(0.3, 1.0) s, gain clamped to [0.25, 16]); short exposures -> high gain -> more noise
  noise        shot + read noise in electrons (full well U(2k, 8k) e-, read noise U(2, 6) e-) amplified by the gain
  optics       vignetting 1 - s r^2 with s U(0.15, 0.45); lens softness Gaussian sigma U(0.3, 0.8) px
  colour       white-balance gains +-6 %, sRGB gamma, mild S-curve, clipping; a few hot pixels
Frame time stays the simulator's mid-exposure of the k renders used (k covers exposure + readout, at most one frame period).
"""
import numpy as np
import cv2

FRAME_STEPS = 10      # 200 Hz IMU steps per 20 Hz frame: the most renders the simulator keeps per frame
E_NOMINAL = 0.020     # the renders' brightness corresponds to a 20 ms exposure at gain 1


def real_camera(rng, imu_rate_hz):
    dt = 1.0 / imu_rate_hz
    exposure = float(rng.uniform(0.0, 0.05))
    e_eff = max(exposure, dt)
    readout = float(rng.uniform(0.010, 0.030))
    k = int(min(FRAME_STEPS, max(1, round((e_eff + readout) / dt))))
    readout = float(max(0.0, min(readout, k * dt - e_eff)))
    tau = float(rng.uniform(0.3, 1.0)); full_well = float(rng.uniform(2000, 8000)); read_e = float(rng.uniform(2, 6))
    vig = float(rng.uniform(0.15, 0.45)); soft = float(rng.uniform(0.3, 0.8))
    wb = (1.0 + rng.uniform(-0.06, 0.06, 3)).astype(np.float32)
    target = float(rng.uniform(0.14, 0.22))
    state = dict(gain=None, weights=None, vmap=None, hot=None)
    alpha = 1.0 - np.exp(-(FRAME_STEPS * dt) / tau)

    def setup(H, W, r):
        # row weights over the k renders: render j covers [t_j - dt/2, t_j + dt/2], t_j = -(k-1-j) dt (closing step = 0);
        # row y's exposure ends readout*(1 - y/(H-1)) before the closing step and lasts e_eff
        t = -(k - 1 - np.arange(k)) * dt
        end = -readout * (1.0 - np.arange(H) / max(1, H - 1))
        lo = np.maximum(t[None, :] - dt / 2, (end - e_eff)[:, None]); hi = np.minimum(t[None, :] + dt / 2, end[:, None])
        w = np.clip(hi - lo, 0, None); w /= w.sum(1, keepdims=True)
        state['weights'] = w.astype(np.float32)                                     # (H, k)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        rr = ((xx - (W - 1) / 2) ** 2 + (yy - (H - 1) / 2) ** 2) / (((W - 1) / 2) ** 2 + ((H - 1) / 2) ** 2)
        state['vmap'] = (1.0 - vig * rr)[..., None].astype(np.float32)
        n_hot = max(1, int(H * W * 1e-4))
        state['hot'] = (r.integers(0, H, n_hot), r.integers(0, W, n_hot), r.uniform(0.05, 0.4, n_hot).astype(np.float32))

    def develop(renders, r):
        K, H, W, _ = renders.shape
        if state['weights'] is None:
            setup(H, W, r)
        w = state['weights'][:, -K:] if K < k else state['weights']
        w = w / w.sum(1, keepdims=True)
        lin = np.power(np.clip(renders[-w.shape[1]:], 0.0, 1.0), 2.2).astype(np.float32)
        img = np.einsum('yk,kyxc->yxc', w, lin)                                       # rolling shutter + motion blur
        img = cv2.GaussianBlur(img, (0, 0), soft)
        img = img * state['vmap'] * (exposure / E_NOMINAL if exposure > 0 else dt / E_NOMINAL)
        # auto exposure on a centre-weighted mean of the green channel
        m = float((img[..., 1] * state['vmap'][..., 0] ** 2).mean() / (state['vmap'] ** 2).mean()) + 1e-6
        want = float(np.clip(target / m, 0.25, 16.0))
        state['gain'] = want if state['gain'] is None else float(np.exp((1 - alpha) * np.log(state['gain']) + alpha * np.log(want)))
        g = state['gain']
        # noise in electrons: var(y) = g y / fw + (g rn / fw)^2 with y = g s
        y = img * g
        sigma = np.sqrt(np.clip(g * y / full_well, 0, None) + (g * read_e / full_well) ** 2)
        y = y + sigma * r.standard_normal(y.shape).astype(np.float32)
        hy, hx, hv = state['hot']; y[hy, hx, :] += hv[:, None] * g
        y = np.clip(y * wb, 0.0, 1.0)
        out = np.power(y, 1 / 2.2)
        out = out + 0.08 * (out - 0.5) * (1 - np.abs(2 * out - 1))                  # mild S-curve
        return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)

    meta = dict(exposure_sampled_seconds=exposure, rolling_readout_seconds=readout, ae_tau=tau, full_well=full_well,
                read_noise=read_e, vignetting=vig, lens_sigma_px=soft, white_balance=[float(v) for v in wb])
    return k, develop, meta
