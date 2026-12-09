"""v7 sensor layer: real-camera / real-IMU effects applied to a rendered 320x240 green replay feed, calibrated to the
real reference flights (realstats.py on M3ED / EuRoC). Output = a new feed folder (frames.g8, imu.f64, config.json, ...).

    python sensor7.py SRC_FEED DST_FEED [--effects all|ae,noise,vig,drop,td,vib,calib,mount] [--seed S]

Per-episode parameters are drawn from a generator seeded by (seed, episode name) and written to DST/sensor7.json.
Image effects work in linear light ((v/255)^2.2), in this order:
  optics lens / sensor MTF: Gaussian blur, sigma ~ U(0.35, 0.60) px at 320x240 (renders are sharper than real images
         of the same angular detail: Laplacian / pixel variance 1.3 vs real 0.5-1.0)
  vig    lens vignetting  1 - v r^2, v ~ U(0.08, 0.30)
  ae     auto-exposure: target mean (linear) T ~ U(0.06, 0.17) (8-bit 74..114 as the real flights); a slow loop (tau
         U(0.5, 1.5) s) on a centre-weighted meter times a Poisson exposure-step process (U(3, 18) steps/min, |log step|
         U(0.12, 0.40)) -> discrete jumps like EuRoC / M3ED (realstats: 5-29 jumps > 8 grey levels / min). Gain in [1/8, 8].
  noise  shot + read noise in electrons after the gain (full well U(6000, 14000) e- per binned pixel, read noise
         U(4, 10) e-), i.e. ~1 grey level at mid grey and gain 1 (real flights: Immerkaer sigma 0.8-1.1).
  tone   output transfer curve y^(1/G), G ~ U(1.0, 1.6) (machine-vision cameras such as EuRoC's MT9V034 / M3ED's AR0144
         deliver near-linear output; sRGB-encoded renders (G 2.2) have ~half the real RMS contrast at the same mean); without
         'tone' the sRGB curve is kept. The AE target is a mean of 70-115 grey levels in the output encoding.
  (clip to [0, 1], 8 bit)
  drop   dropped frames filled exactly like viobench regularize.py: a gap of n intervals -> n-1 repeats of the previous
         image at the nominal stamps (IMU untouched). Process per episode: 50 % clean, else isolated drops at rate
         U(0.1 %, 1.5 %) + "half-rate" stretches (every other frame repeated, EuRoC V2_03 style) entered at rate
         U(0, 0.004) per frame, length U(10, 60) frames.
IMU / calibration effects:
  vib    rotor vibration on the accelerometer (and a little on the gyro): 2 rotor harmonics at f0 ~ U(55, 95) Hz and
         2 f0 (aliased at 200 Hz), f0 modulated +-6 % with the thrust (|a|), random per-axis amplitudes, + broadband
         part high-passed at 20 Hz (v2; v1 = sensor7_v1.py put white noise into the motion band); accel RMS U(0.8, 2.4) m/s^2, gyro RMS U(0.005, 0.03) rad/s (real: acc RMS > 20 Hz 1.3-2.7, peaky spectrum).
  td     camera-IMU time offset: the IMU stream is resampled so the image lags by td ~ N(0, 4 ms) clipped to +-10 ms.
  calib  given vs true intrinsics: fx, fy x (1 + N(0, 0.003)), cx, cy + N(0, 0.5 px)  (config only; images untouched).
  mount  IMU mounted in another orientation: one of the 24 axis-aligned rotations x a small random tilt (<= 3 deg), plus a
         camera-IMU lever arm of 2-10 cm; IMU samples rotated and lever-arm corrected, T_cam_imu updated (exact).
"""
import sys, json, shutil, argparse, hashlib, itertools
from pathlib import Path
import numpy as np
import cv2
OPT_LO, OPT_HI = 0.35, 0.60
import os
if os.environ.get("S7_OPT"): OPT_LO = OPT_HI = float(os.environ["S7_OPT"])   # calibration runs
if os.environ.get("S7_OPT_RANGE"): OPT_LO, OPT_HI = (float(v) for v in os.environ["S7_OPT_RANGE"].split(","))   # v8: 0.55,0.85 (native-res Laplacian / corners like real)

ALL = ['optics', 'vig', 'ae', 'tone', 'noise', 'drop', 'td', 'vib', 'calib', 'mount']
CHUNK = 200
VIB_HP_HZ = float(os.environ.get('S7_VIB_HP', 20.0))   # v2: broadband vibration only above 20 Hz (S7_VIB_HP=0: v1)


def rng_for(seed, name, tag):
    h = int(hashlib.sha1(f'{seed}/{name}/{tag}'.encode()).hexdigest()[:12], 16)
    return np.random.default_rng(h)


def rot24():
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3))
            for i, (j, s) in enumerate(zip(perm, signs)): M[i, j] = s
            if np.linalg.det(M) > 0: out.append(M)
    return out


def small_rot(rng, max_deg):
    ax = rng.normal(size=3); ax /= np.linalg.norm(ax); th = np.radians(rng.uniform(0, max_deg))
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def drop_pattern(rng, n):
    """bool per frame: True = this frame is replaced by a repeat of the previous delivered image."""
    rep = np.zeros(n, bool)
    p = dict(clean=bool(rng.random() < 0.5))
    if p['clean']: return rep, p
    r_iso = float(rng.uniform(0.001, 0.015)); r_str = float(rng.uniform(0.0, 0.004))
    p.update(isolated_rate=r_iso, stretch_rate=r_str)
    k = 1
    while k < n:
        if rng.random() < r_str:
            L = int(rng.integers(10, 61))
            rep[k:k + L:2] = True; k += L; continue
        if rng.random() < r_iso: rep[k] = True
        k += 1
    rep[0] = False
    return rep, p


def ae_gain(lin_means, rng, fps=20, gamma=1 / 2.2):
    """exposure-gain sequence: a slow AE loop toward a target mean (time constant tau) times a piecewise-constant
    exposure-step process (Poisson steps, rate U(3, 18)/min, |step| U(0.12, 0.40) in log gain, signs biased to pull the
    total gain back toward what the loop wants) -> discrete jumps like the real cameras' AE (realstats on M3ED / EuRoC:
    5-29 jumps > 8 grey levels per minute, |d mean| p99 4.5-14)."""
    T = float(rng.uniform(70, 115)) / 255.0; tau = float(rng.uniform(0.5, 1.5)); lam = float(rng.uniform(3, 18)) / 60.0
    smin, smax = 0.12, 0.40
    al = 1 - np.exp(-1.0 / (fps * tau))
    g = np.empty(len(lin_means)); lg = None; J = 0.0
    for k, m in enumerate(lin_means):
        want = float(np.log(np.clip((T / max(m, 1e-4)) ** (1 / gamma), 1 / 8, 8)))   # m = mean of the encoded render (lin^gamma)
        lg = want if lg is None else lg + al * (want - lg)
        if rng.random() < lam / fps:
            step = rng.uniform(smin, smax)
            sgn = -np.sign(J) if (J != 0 and rng.random() < 0.5 + min(abs(J), 0.6) / 1.2) else rng.choice((-1.0, 1.0))
            J = float(np.clip(J + sgn * step, -0.8, 0.8))
        g[k] = float(np.exp(np.clip(lg + J, np.log(1 / 8), np.log(8))))
    return g, dict(target_8bit=T * 255, tau=tau, steps_per_min=lam * 60)


def hp(x, t, fc=VIB_HP_HZ):
    """FFT high-pass (> fc Hz) of white samples: the broadband vibration must not add noise in the 0.2-5 Hz motion band
    (sensor7 v1 had white broadband here: 0.11-0.22 m/s^2 rms in 0.2-5 Hz, ~ the flights' own motion content)."""
    if fc <= 0: return x
    X = np.fft.rfft(x, axis=0); f = np.fft.rfftfreq(len(x), float(np.median(np.diff(t)))); X[f < fc] = 0
    return np.fft.irfft(X, len(x), axis=0)


def vibration(t, acc, rng):
    n = len(t)
    f0 = float(rng.uniform(55, 95)); arms = float(rng.uniform(0.8, 2.4)); grms = float(rng.uniform(0.005, 0.03))
    an = np.linalg.norm(acc, axis=1); an_s = np.convolve(an, np.ones(20) / 20, mode='same')
    f = f0 * (1 + 0.06 * np.clip((an_s - an_s.mean()) / max(an_s.std(), 1e-6), -2, 2) / 2)
    phase = 2 * np.pi * np.cumsum(f * np.gradient(t))
    wa = rng.normal(size=(3, 2)); wa2 = rng.normal(size=(3, 2))
    sig = np.stack([wa[i, 0] * np.sin(phase + wa[i, 1]) + 0.5 * wa2[i, 0] * np.sin(2 * phase + wa2[i, 1]) for i in range(3)], 1)
    bb = hp(rng.normal(size=(n, 3)), t) * 0.35
    a = sig + bb; a *= arms / np.sqrt(np.mean(np.sum(a * a, 1)))
    wg = rng.normal(size=(3, 2))
    gsig = np.stack([wg[i, 0] * np.sin(phase + wg[i, 1]) for i in range(3)], 1) + hp(rng.normal(size=(n, 3)), t) * 0.3
    gsig *= grms / np.sqrt(np.mean(np.sum(gsig * gsig, 1)))
    return a, gsig, dict(f0=f0, acc_rms=arms, gyro_rms=grms)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('dst'); ap.add_argument('--effects', default='all')
    ap.add_argument('--seed', type=int, default=7); a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    eff = set(ALL if a.effects == 'all' else a.effects.split(','))
    n, h, w = (int(x) for x in (src / 'shape.txt').read_text().split()[:3])
    cfg = json.loads((src / 'config.json').read_text())
    imu = np.fromfile(src / 'imu.f64').reshape(-1, 7)
    name = src.name; P = dict(effects=sorted(eff), seed=a.seed, src=str(src))
    tmp = dst.with_name(dst.name + '.tmp'); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    for f in ('gt.f64', 'frame_times.f64'): shutil.copy(src / f, tmp / f)
    fr = np.memmap(src / 'frames.g8', dtype=np.uint8, mode='r', shape=(n, h, w))
    lut = np.power(np.arange(256) / 255.0, 2.2).astype(np.float32)
    # vignetting map + centre weights for the AE meter
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rr = ((xx - (w - 1) / 2) ** 2 + (yy - (h - 1) / 2) ** 2) / (((w - 1) / 2) ** 2 + ((h - 1) / 2) ** 2)
    vmap = np.ones((h, w), np.float32)
    if 'vig' in eff:
        v = float(rng_for(a.seed, name, 'vig').uniform(0.08, 0.30)); vmap = (1 - v * rr).astype(np.float32); P['vignetting'] = v
    cw = np.exp(-rr / 0.5).astype(np.float32); cw /= cw.sum()
    osig = 0.0
    if 'optics' in eff:
        osig = float(rng_for(a.seed, name, 'optics').uniform(OPT_LO, OPT_HI)); P['optics_sigma_px'] = osig
    # pass 1: AE meter on the (vignetted) linear render
    gains = np.ones(n)
    gam = 1 / 2.2
    if 'tone' in eff:
        gam = float(1.0 / rng_for(a.seed, name, 'tone').uniform(1.0, 1.6)); P['output_gamma'] = gam   # machine-vision cameras: linear (1.0) .. mild curve
    if 'ae' in eff:
        means = np.array([float((np.power(lut[fr[k, ::2, ::2]] * vmap[::2, ::2], gam) * cw[::2, ::2]).sum() / cw[::2, ::2].sum()) for k in range(n)])
        gains, P['ae'] = ae_gain(means, rng_for(a.seed, name, 'ae'), gamma=gam)
    if 'noise' in eff:
        r = rng_for(a.seed, name, 'noise'); fw = float(r.uniform(6000, 14000)); rn = float(r.uniform(4, 10)); P['noise'] = dict(full_well=fw, read_e=rn)
    rep = np.zeros(n, bool)
    if 'drop' in eff:
        rep, P['drop'] = drop_pattern(rng_for(a.seed, name, 'drop'), n); P['drop']['repeats'] = int(rep.sum())
    rn_img = rng_for(a.seed, name, 'pix')
    with open(tmp / 'frames.g8', 'wb') as out:
        last = None
        for k0 in range(0, n, CHUNK):
            k1 = min(n, k0 + CHUNK)
            lin = lut[np.asarray(fr[k0:k1])]
            if osig > 0: lin = np.stack([cv2.GaussianBlur(x, (0, 0), osig) for x in lin])
            lin = lin * vmap[None]
            y = lin * gains[k0:k1, None, None].astype(np.float32)
            if 'noise' in eff:
                g = gains[k0:k1, None, None].astype(np.float32)
                sig = np.sqrt(np.clip(g * y / fw, 0, None) + (g * rn / fw) ** 2)
                y = y + sig * rn_img.standard_normal(y.shape, dtype=np.float32)
            o = np.clip(np.rint(np.power(np.clip(y, 0, 1), gam) * 255), 0, 255).astype(np.uint8)
            for i in range(k1 - k0):
                if rep[k0 + i] and last is not None: o[i] = last
                last = o[i].copy()
            out.write(o.tobytes())
    # IMU
    t = imu[:, 0].copy(); acc = imu[:, 1:4].copy(); gyr = imu[:, 4:7].copy()
    if 'td' in eff:
        td = float(np.clip(rng_for(a.seed, name, 'td').normal(0, 0.004), -0.010, 0.010)); P['td_s'] = td
        # image lags the IMU by td: the IMU value delivered at time t is the true one at t + td (image shows t - td)
        acc = np.stack([np.interp(t + td, t, acc[:, j]) for j in range(3)], 1); gyr = np.stack([np.interp(t + td, t, gyr[:, j]) for j in range(3)], 1)
    if 'vib' in eff:
        va, vg, P['vib'] = vibration(t, acc, rng_for(a.seed, name, 'vib')); acc = acc + va; gyr = gyr + vg
    T = np.array(cfg['T_cam_imu'], float)
    if 'mount' in eff:
        r = rng_for(a.seed, name, 'mount'); Rs = rot24(); M = Rs[int(r.integers(len(Rs)))] @ small_rot(r, 3.0)   # new IMU axes: x_new = M x_old
        lev = r.normal(size=3); lev *= r.uniform(0.02, 0.10) / np.linalg.norm(lev)          # IMU position in the old IMU frame (m)
        # accelerometer at the new position: a' = a + dw/dt x r + w x (w x r) (old axes), then rotate
        dw = np.gradient(gyr, t, axis=0)
        acc = acc + np.cross(dw, lev) + np.cross(gyr, np.cross(gyr, lev))
        acc = acc @ M.T; gyr = gyr @ M.T
        # T_cam_imu' maps new-IMU coordinates to the camera: p_cam = R_ci (M^T p_new + lev) + t_ci
        Rci, tci = T[:3, :3], T[:3, 3]
        T2 = np.eye(4); T2[:3, :3] = Rci @ M.T; T2[:3, 3] = Rci @ lev + tci; T = T2
        P['mount'] = dict(M=M.round(4).tolist(), lever_m=lev.round(4).tolist())
    cfg2 = dict(cfg); cfg2['T_cam_imu'] = T.tolist()
    if 'calib' in eff:
        r = rng_for(a.seed, name, 'calib'); sf = 1 + r.normal(0, 0.003, 2); dc = r.normal(0, 0.5, 2)
        cfg2['fx'] = cfg['fx'] * sf[0]; cfg2['fy'] = cfg['fy'] * sf[1]; cfg2['cx'] = cfg['cx'] + dc[0]; cfg2['cy'] = cfg['cy'] + dc[1]
        P['calib'] = dict(f_scale=sf.tolist(), dc_px=dc.tolist())
    np.ascontiguousarray(np.column_stack([t, acc, gyr]), dtype='<f8').tofile(tmp / 'imu.f64')
    (tmp / 'config.json').write_text(json.dumps(cfg2))
    shutil.copy(src / 'shape.txt', tmp / 'shape.txt')
    (tmp / 'sensor7.json').write_text(json.dumps(P, indent=1))
    shutil.rmtree(dst, ignore_errors=True); tmp.rename(dst)
    print(dst, json.dumps({k: v for k, v in P.items() if k not in ('src',)})[:300])


if __name__ == '__main__':
    main()
