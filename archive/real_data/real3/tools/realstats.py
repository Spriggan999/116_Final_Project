"""Realism statistics of 320x240 green replay feeds (frames.g8 + imu.f64 + gt.f64 + frame_times.f64 + config.json).

    python realstats.py run SET [SET ...] [--workers 8]            per-episode stats -> real3/stats/<set>__<ep>.json (cached)
    python realstats.py one FEED_DIR [--out JSON]                   stats of one feed (prints JSON)

Sets are folders in /tmp/learned-<uid>/feeds or absolute paths. Everything is computed on the green channel the models see.
"Angular" image statistics (suffix _a) are computed after area-downsampling the frame to a common angular resolution
F_REF px/rad (only downsampling: a feed with fx < F_REF stays native), so narrow-FOV real cameras and wide-FOV sims compare
the same scene detail per degree. Native statistics (no suffix) are what a model sees in pixels.
"""
import sys, os, json, argparse
from pathlib import Path
import numpy as np
import cv2

FEEDS = Path(f'/tmp/learned-{os.getuid()}/feeds')
OUT = Path('/var/tmp/realism-94445/real3/stats')
F_REF = 100.0          # px / rad of the angular-normalised statistics (hfov 116 deg at 320 px)
IMG_STEP = 10          # every 10th frame for the per-image statistics
KLT_WIN = 20           # track length (frames) of the KLT survival windows
KLT_EVERY = 60         # a KLT window starts every 60 frames
N_CORNERS = 150


def load(d):
    d = Path(d)
    n, h, w = (int(x) for x in (d / 'shape.txt').read_text().split()[:3])
    fr = np.memmap(d / 'frames.g8', dtype=np.uint8, mode='r', shape=(n, h, w))
    imu = np.fromfile(d / 'imu.f64').reshape(-1, 7)
    gt = np.fromfile(d / 'gt.f64').reshape(n, 7)
    ft = np.fromfile(d / 'frame_times.f64')
    cfg = json.loads((d / 'config.json').read_text())
    return fr, imu, gt, ft, cfg


def quat_to_R(q):   # x y z w
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def immerkaer_blocks(img, bs=16):
    """noise sigma per block (Immerkaer 1996) and block gradient energy -> sigma of the flattest 20 % blocks (median)."""
    f = img.astype(np.float32)
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    r = np.abs(cv2.filter2D(f, -1, k, borderType=cv2.BORDER_REFLECT))[1:-1, 1:-1]
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)[1:-1, 1:-1]; gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)[1:-1, 1:-1]
    g = gx * gx + gy * gy
    H, W = r.shape; H -= H % bs; W -= W % bs
    rb = r[:H, :W].reshape(H // bs, bs, W // bs, bs).mean((1, 3)).ravel()
    gb = g[:H, :W].reshape(H // bs, bs, W // bs, bs).mean((1, 3)).ravel()
    mb = f[1:-1, 1:-1][:H, :W].reshape(H // bs, bs, W // bs, bs).mean((1, 3)).ravel()
    ok = (mb > 8) & (mb < 247)                       # not clipped
    if ok.sum() < 10: return float('nan')
    rb, gb = rb[ok], gb[ok]
    sel = rb[np.argsort(gb)[:max(3, len(gb) // 5)]]
    return float(np.median(sel) * np.sqrt(np.pi / 2) / 6.0)


def corner_stats(img):
    """Shi-Tomasi: lambda_min map (blockSize 3, Sobel 3) on [0,255] floats, 5x5 NMS maxima -> rank-50 / rank-200 strength
    and counts above absolute thresholds (per 10k px)."""
    f = img.astype(np.float32)
    lm = cv2.cornerMinEigenVal(f, 3, 3)
    lm[:4] = lm[-4:] = 0; lm[:, :4] = lm[:, -4:] = 0
    mx = cv2.dilate(lm, np.ones((5, 5), np.uint8))
    v = np.sort(lm[(lm == mx) & (lm > 0)])[::-1]
    area = img.shape[0] * img.shape[1] / 1e4
    r = lambda k: float(v[k]) if len(v) > k else 0.0
    return r(49), r(199), float(np.sum(v > 1e3) / area), float(np.sum(v > 1e4) / area)


def grad_stats(img):
    f = img.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3) / 8; gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3) / 8
    g = np.sqrt(gx * gx + gy * gy)[2:-2, 2:-2].ravel()
    return [float(np.mean(g > t)) for t in (2, 5, 10, 20, 40)] + [float(np.percentile(g, p)) for p in (50, 90, 99)]


def angular(img, fx):
    s = F_REF / fx
    if s >= 1.0: return img
    return cv2.resize(img, (max(8, int(round(img.shape[1] * s))), max(8, int(round(img.shape[0] * s)))), interpolation=cv2.INTER_AREA)


def welch(x, fs, nper=256):
    x = x - x.mean()
    if len(x) < nper: return None, None
    win = np.hanning(nper); step = nper // 2
    segs = [x[i:i + nper] * win for i in range(0, len(x) - nper + 1, step)]
    P = np.mean([np.abs(np.fft.rfft(s)) ** 2 for s in segs], 0) / (fs * (win ** 2).sum())
    P[1:-1] *= 2
    return np.fft.rfftfreq(nper, 1 / fs), P


def imu_stats(imu):
    t = imu[:, 0]; dt = np.median(np.diff(t)); fs = 1.0 / dt
    out = dict(imu_rate=float(fs))
    a = imu[:, 1:4]; g = imu[:, 4:7]
    an = np.linalg.norm(a, axis=1)
    out['acc_norm_max'] = float(an.max()); out['acc_norm_p99'] = float(np.percentile(an, 99))
    out['gyro_abs_max'] = float(np.abs(g).max())
    for name, x in (('acc', a), ('gyro', g)):
        tot_hi, tot_mid, tot_lo, peaks = 0.0, 0.0, 0.0, []
        for j in range(3):
            fq, P = welch(x[:, j], fs)
            if fq is None: continue
            df = fq[1] - fq[0]
            tot_hi += P[(fq >= 20)].sum() * df            # 20 Hz .. Nyquist
            tot_mid += P[(fq >= 5) & (fq < 20)].sum() * df
            tot_lo += P[(fq > 0.2) & (fq < 5)].sum() * df
            band = (fq >= 20)
            peaks.append((P[band].max(), fq[band][np.argmax(P[band])]))
        out[f'{name}_rms_hi'] = float(np.sqrt(tot_hi))     # vibration / sensor noise: > 20 Hz
        out[f'{name}_rms_mid'] = float(np.sqrt(tot_mid))
        out[f'{name}_rms_lo'] = float(np.sqrt(tot_lo))     # motion
        if peaks:
            out[f'{name}_peak_hz'] = float(max(peaks)[1])
            # peakiness: max PSD / median PSD in the >20 Hz band (rotor harmonics -> large; white noise -> ~2-4)
            fq, P = welch(np.linalg.norm(x, axis=1), fs)
            b = P[fq >= 20]; out[f'{name}_peakiness'] = float(b.max() / max(np.median(b), 1e-30))
    # gyro white noise: std of the first difference / sqrt(2) (rad/s per sample)
    out['gyro_diff_sigma'] = float(np.median(np.abs(np.diff(g, axis=0)), axis=0).mean() * 1.4826 / np.sqrt(2))
    out['acc_diff_sigma'] = float(np.median(np.abs(np.diff(a, axis=0)), axis=0).mean() * 1.4826 / np.sqrt(2))
    return out


def gyro_cam(imu, cfg):
    R_ci = np.array(cfg['T_cam_imu'])[:3, :3]
    return imu[:, 0], imu[:, 4:7] @ R_ci.T


def rot_integral(t, w, t0, t1):
    """integral of the camera angular velocity over [t0, t1] (vectorised; small-angle), trapezoid on a cumulative sum."""
    cw = np.concatenate([np.zeros((1, 3)), np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(t)[:, None], 0)])
    f = lambda q: np.stack([np.interp(q, t, cw[:, j]) for j in range(3)], -1)
    return f(t1) - f(t0)


def time_offset(fr, ft, imu, cfg, step=1):
    """cam-IMU lag: global image shift between consecutive frames (phase correlation on a Hann window) vs the shift the
    gyro predicts, for lags -60..+60 ms; returns (lag_ms of best R^2 (positive = image late), R^2 at best, R^2 at 0)."""
    n = len(ft); fx, fy = cfg['fx'], cfg['fy']
    idx = np.arange(1, n, step)
    win = cv2.createHanningWindow((fr.shape[2], fr.shape[1]), cv2.CV_32F)
    sh = np.zeros((len(idx), 2)); resp = np.zeros(len(idx))
    prev_k = None; prev = None
    for i, k in enumerate(idx):
        a = np.asarray(fr[k - 1], np.float32) if prev_k != k - 1 else prev
        b = np.asarray(fr[k], np.float32)
        (dx, dy), r = cv2.phaseCorrelate(a, b, win)
        sh[i] = (dx, dy); resp[i] = r; prev, prev_k = b, k
    t, wc = gyro_cam(imu, cfg)
    good = (resp > 0.05) & (np.abs(sh).max(1) < 40)
    if good.sum() < 50: return float('nan'), float('nan'), float('nan')
    best = (-1, 0.0); r0 = float('nan')
    for lag in np.arange(-0.060, 0.0605, 0.0025):
        th = rot_integral(t, wc, ft[idx - 1] - lag, ft[idx] - lag)    # image at time ft shows the scene at ft - lag
        # camera rotating +y (right-handed, y down) moves the image to the left: dx ~ -fx * th_y ; dy ~ +fy * th_x
        px = np.concatenate([-fx * th[good, 1], fy * th[good, 0]]); ob = np.concatenate([sh[good, 0], sh[good, 1]])
        c = np.corrcoef(px, ob)[0, 1]; r2 = float(np.sign(c) * c * c)
        if abs(lag) < 1e-6: r0 = r2
        if r2 > best[0]: best = (r2, lag)
    return float(best[1] * 1000), float(best[0]), r0


def klt_stats(fr, gt, ft, cfg):
    """KLT survival (fwd-bwd < 1 px) over KLT_WIN frames and derotated parallax per metre travelled (~ inverse depth)."""
    n = len(ft); fx, fy, cx, cy = cfg['fx'], cfg['fy'], cfg['cx'], cfg['cy']
    R = quat_to_R(gt[:, 3:7]); p = gt[:, :3]
    surv5, surv10, surv20, flow, invd, invd_fast = [], [], [], [], [], []
    lk = dict(winSize=(15, 15), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
    for s in range(0, n - KLT_WIN - 1, KLT_EVERY):
        img = np.asarray(fr[s])
        pts = cv2.goodFeaturesToTrack(img, N_CORNERS, 0.01, 7)
        if pts is None or len(pts) < 10: surv5.append(0); surv10.append(0); surv20.append(0); continue
        alive = np.ones(len(pts), bool); n0 = len(pts); cur = pts.copy(); prev_img = img
        for j in range(1, KLT_WIN + 1):
            nxt = np.asarray(fr[s + j])
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_img, nxt, cur, None, **lk)
            p0r, st2, _ = cv2.calcOpticalFlowPyrLK(nxt, prev_img, p1, None, **lk)
            ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm((p0r - cur)[:, 0], axis=1) < 1.0) & alive
            ok &= (p1[:, 0, 0] >= 0) & (p1[:, 0, 0] < img.shape[1]) & (p1[:, 0, 1] >= 0) & (p1[:, 0, 1] < img.shape[0])
            if ok.sum() >= 5:
                a = cur[ok, 0]; b = p1[ok, 0]
                flow.append(float(np.median(np.linalg.norm(b - a, axis=1))))
                # derotate with the ground-truth relative rotation (camera k-1 -> k), parallax angle per metre
                k0, k1 = s + j - 1, s + j
                d = np.linalg.norm(p[k1] - p[k0])
                if d > 0.01 and not np.array_equal(np.asarray(fr[k0]), nxt):
                    R01 = R[k1].T @ R[k0]                      # vector in cam k0 -> cam k1
                    ba = np.stack([(a[:, 0] - cx) / fx, (a[:, 1] - cy) / fy, np.ones(len(a))], 1); ba /= np.linalg.norm(ba, axis=1, keepdims=True)
                    bb = np.stack([(b[:, 0] - cx) / fx, (b[:, 1] - cy) / fy, np.ones(len(b))], 1); bb /= np.linalg.norm(bb, axis=1, keepdims=True)
                    ra = ba @ R01.T
                    ang = np.arccos(np.clip(np.sum(ra * bb, 1), -1, 1))
                    invd.append(float(np.median(ang) / d))
            alive = ok; cur = p1; prev_img = nxt
            if j == 5: surv5.append(alive.sum() / n0)
            if j == 10: surv10.append(alive.sum() / n0)
            if j == 20: surv20.append(alive.sum() / n0)
    out = dict(klt_surv_5=float(np.mean(surv5)) if surv5 else float('nan'), klt_surv_10=float(np.mean(surv10)) if surv10 else float('nan'),
               klt_surv_20=float(np.mean(surv20)) if surv20 else float('nan'),
               flow_px_med=float(np.median(flow)) if flow else float('nan'), flow_rad_med=float(np.median(flow) / fx) if flow else float('nan'),
               invdepth_med=float(np.median(invd)) if invd else float('nan'), invdepth_p90=float(np.percentile(invd, 90)) if invd else float('nan'))
    return out


def motion_stats(gt, ft, imu, cfg):
    p = gt[:, :3]; R = quat_to_R(gt[:, 3:7]); dt = np.diff(ft)
    v = np.diff(p, axis=0) / dt[:, None]
    sp = np.linalg.norm(v, axis=1)
    vc = np.einsum('nji,nj->ni', R[1:], v)                    # velocity in camera-k axes
    m = sp > 0.3
    ang = np.degrees(np.arccos(np.clip(vc[m, 2] / sp[m], -1, 1))) if m.sum() else np.array([np.nan])
    t, wc = gyro_cam(imu, cfg); wn = np.linalg.norm(wc, axis=1)
    return dict(duration=float(ft[-1] - ft[0]), speed_mean=float(sp.mean()), speed_p95=float(np.percentile(sp, 95)),
                path=float(np.sum(sp * dt)), vel_axis_angle_med=float(np.median(ang)), vel_axis_backward=float(np.mean(ang > 90)),
                gyro_norm_mean=float(wn.mean()), gyro_norm_p95=float(np.percentile(wn, 95)),
                frame_dt_std_ms=float(np.std(dt) * 1000), frame_dt_max_ms=float(dt.max() * 1000))


def episode_stats(d):
    fr, imu, gt, ft, cfg = load(d)
    n = len(ft); fx = cfg['fx']
    out = dict(name=Path(d).name, n=n, fx=fx, cx_off=cfg['cx'] - (cfg['width'] - 1) / 2, cy_off=cfg['cy'] - (cfg['height'] - 1) / 2,
               hfov=float(np.degrees(2 * np.arctan(cfg['width'] / 2 / fx))))
    # brightness / exposure / repeats on every frame
    mean = np.array([fr[k, ::4, ::4].mean() for k in range(n)])
    dm = np.abs(np.diff(mean))
    rep = np.array([np.array_equal(fr[k], fr[k + 1]) for k in range(n - 1)])
    runs, r = [], 0
    for x in rep:
        if x: r += 1
        elif r: runs.append(r); r = 0
    if r: runs.append(r)
    mins = (ft[-1] - ft[0]) / 60
    nr = ~rep
    dmr = dm[nr] / np.maximum(mean[1:][nr], 1)
    out.update(bright_mean=float(mean.mean()), bright_p5=float(np.percentile(mean, 5)), bright_p95=float(np.percentile(mean, 95)),
               bright_std_t=float(np.std(mean)), dark_frac=float(np.mean(mean < 40)),
               jumps8_per_min=float(np.sum(dm[nr] > 8) / mins), jumps_rel10_per_min=float(np.sum(dmr > 0.10) / mins),
               dmean_p99=float(np.percentile(dm[nr], 99)) if nr.any() else 0.0,
               repeats_per_min=float(rep.sum() / mins), repeats=int(rep.sum()), repeat_runs=len(runs), repeat_maxrun=int(max(runs) if runs else 0))
    # per-image statistics on every IMG_STEP-th frame (native and angular)
    t_imu, wc = gyro_cam(imu, cfg); wn = np.linalg.norm(wc, axis=1)
    rows = []
    for k in range(0, n, IMG_STEP):
        im = np.asarray(fr[k]); ia = angular(im, fx)
        lap = float(cv2.Laplacian(im, cv2.CV_32F).var()); lapa = float(cv2.Laplacian(ia, cv2.CV_32F).var())
        sd = float(im.std()); sda = float(ia.std())
        c50, c200, n3, n4 = corner_stats(im); c50a, c200a, n3a, n4a = corner_stats(ia)
        g = grad_stats(im); ga = grad_stats(ia)
        rows.append([lap, lapa, sd, sda, lap / max(sd * sd, 1), lapa / max(sda * sda, 1), c50, c200, n3, n4, c50a, c200a, n3a, n4a,
                     immerkaer_blocks(im), float(np.mean(im >= 250)), float(np.mean(im <= 5)),
                     float(np.interp(ft[k], t_imu, wn))] + g + ga)
    A = np.array(rows)
    names = ['lapvar', 'lapvar_a', 'rms_contrast', 'rms_contrast_a', 'lap_rel', 'lap_rel_a', 'corner50', 'corner200', 'corners_1e3', 'corners_1e4',
             'corner50_a', 'corner200_a', 'corners_1e3_a', 'corners_1e4_a', 'noise_sigma', 'clip_hi', 'clip_lo', 'omega']
    gn = ['grad_gt2', 'grad_gt5', 'grad_gt10', 'grad_gt20', 'grad_gt40', 'grad_p50', 'grad_p90', 'grad_p99']
    names += gn + [x + '_a' for x in gn]
    for i, nm in enumerate(names[:-0 or None]):
        if nm == 'omega': continue
        out[nm] = float(np.nanmedian(A[:, i]))
    # motion blur index: sharpness at fast rotation / at slow rotation (per-flight quartiles of |omega|)
    om = A[:, names.index('omega')]; lv = A[:, 0]
    if len(om) >= 8 and np.ptp(om) > 0:
        lo, hi = np.percentile(om, 25), np.percentile(om, 75)
        out['blur_ratio'] = float(np.median(lv[om >= hi]) / max(np.median(lv[om <= lo]), 1e-6))
    out.update(motion_stats(gt, ft, imu, cfg))
    out.update(imu_stats(imu))
    out.update(klt_stats(fr, gt, ft, cfg))
    lag, r2, r20 = time_offset(fr, ft, imu, cfg)
    out.update(td_ms=lag, td_r2=r2, td_r2_at0=r20)
    return out


def run_one(args):
    s, d = args
    key = OUT / f'{s}__{d.name}.json'
    if key.exists(): return key
    try:
        st = episode_stats(d); st['set'] = s
        key.write_text(json.dumps(st))
    except Exception as e:
        print('FAILED', s, d, repr(e), flush=True)
    return key


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('args', nargs='+'); ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out'); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == 'one':
        st = episode_stats(a.args[0]); s = json.dumps(st, indent=1)
        if a.out: Path(a.out).write_text(s)
        print(s)
    else:
        jobs = []
        for s in a.args:
            base = Path(s) if s.startswith('/') else FEEDS / s
            name = base.name
            jobs += [(name, d) for d in sorted(base.iterdir()) if (d / 'frames.g8').exists()]
        from multiprocessing import Pool
        cv2.setNumThreads(1)
        with Pool(a.workers) as pool:
            for k in pool.imap_unordered(run_one, jobs): print('done', k.name, flush=True)
