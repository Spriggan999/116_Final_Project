"""Training data for the H-Net ViT: replay feeds -> in-memory frame pairs, IMU and per-frame motion targets.

Feeds (5_novel_approaches/learned/tools/make_feeds.py): /tmp/learned-<uid>/feeds/<set>/<flight>/
    frames.g8        uint8 (N, 240, 320) green channel
    imu.f64          (M, 7) [t, ax, ay, az, gx, gy, gz] body frame, 10 rows per frame
    gt.f64           (N, 7) pose of camera k in camera 0 [x y z qx qy qz qw]
    frame_times.f64  (N,)
    config.json      intrinsics (fx differs per flight) and T_cam_imu

Per frame k >= 1 the model sees frames k-1 and k (2x2 averaged to 120x160) and the IMU rows of (t_{k-1}, t_k] plus the
previous frame's rows. Targets, in camera k-1 axes, divided by the frame interval:
    vel = R_{k-1}^T (p_k - p_{k-1}) / dt          (m/s)
    rot = Log(R_{k-1}^T R_k) / dt                 (rad/s)
so the runtime integrates exactly: p_k = p_{k-1} + R_{k-1} vel dt, R_k = R_{k-1} Exp(rot dt).
"""
import json, os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

FEEDS = Path(f'/tmp/learned-{os.getuid()}/feeds')
COMPACT = Path(f'/dev/shm/vit-{os.getuid()}/feeds')     # compact feeds of extra generated flights (houses 200+)
SPLITS = {
    'train': ['train-hard', 'train-med', 'train-xfast', 'normal-dev2', 'bias3-xfast', 'bias3-xxfast', 'hssd3'],
    'gen': ['gen-agile'],
    'val': ['agile-hard-dev', 'agile-xfast-dev', 'normal-dev'],
    'test': ['agile-hard-test', 'agile-xfast-test', 'fresh-hard', 'fresh-xfast', 'heldout', 'test2-hard', 'test2-xfast'],
}
H, W = 120, 160          # model input (2x2 average of 240x320)
IMU_ROWS = 20            # this frame's 10 rows + the previous frame's 10


def quat_to_mat(q):
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def so3_log(R):
    """(..., 3, 3) -> (..., 3) rotation vectors."""
    c = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    th = np.arccos(c)
    v = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    s = np.where(th < 1e-6, 0.5, th / (2 * np.sin(np.maximum(th, 1e-12))))
    return v * s[..., None]


def load_flight(d):
    d = Path(d)
    cfg = json.loads((d / 'config.json').read_text())
    n, h, w = (int(v) for v in (d / 'shape.txt').read_text().split()[:3])
    g = np.fromfile(d / 'frames.g8', dtype=np.uint8).reshape(n, h, w)
    if (h, w) == (H, W):                                                           # compact feed (tools/compact_feed.py)
        small = g
    else:
        small = g.reshape(n, H, 2, W, 2).astype(np.uint16).sum((2, 4))
        small = ((small + 2) >> 2).astype(np.uint8)                               # (n, 120, 160)
    imu = np.fromfile(d / 'imu.f64').reshape(-1, 7)
    gt = np.fromfile(d / 'gt.f64').reshape(n, 7)
    ft = np.fromfile(d / 'frame_times.f64')
    idx = np.searchsorted(imu[:, 0], ft, side='right')
    lo = np.concatenate([[0], idx[:-1]])
    assert np.all(idx - lo == 10) or np.all((idx - lo)[1:] == 10), f'{d}: IMU rows per frame'
    rows = np.zeros((n, 10, 6), np.float32)
    for k in range(n):
        r = imu[max(idx[k] - 10, 0):idx[k], 1:7]
        rows[k, 10 - len(r):] = r
    R = quat_to_mat(gt[:, 3:7]); p = gt[:, :3]
    dt = np.diff(ft)
    vel = np.einsum('kji,kj->ki', R[:-1], p[1:] - p[:-1]) / dt[:, None]            # R_{k-1}^T (p_k - p_{k-1}) / dt
    rot = so3_log(np.einsum('kji,kjl->kil', R[:-1], R[1:])) / dt[:, None]
    return dict(name=f'{d.parent.name}/{d.name}', frames=small, imu=rows, vel=vel.astype(np.float32),
                rot=rot.astype(np.float32), gt=gt, ft=ft, fx=cfg['fx'] / cfg['width'], dt=dt.astype(np.float32))


def flight_dirs(split):
    out = []
    for s in SPLITS[split]:
        root = FEEDS / s if (FEEDS / s).exists() else COMPACT / s
        if root.exists():
            out += sorted(p for p in root.iterdir() if (p / 'frames.g8').exists())
    return out


def load_split(split, workers=8, limit=None):
    if '+' in split:
        return [f for s in split.split('+') for f in load_split(s, workers)]
    dirs = flight_dirs(split)[:limit]
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(load_flight, dirs))


def imu_window(fl, k):
    """(20, 6): IMU rows of frames k-1 and k (the interval ending at frame k last)."""
    return np.concatenate([fl['imu'][k - 1], fl['imu'][k]], 0)


class PairSet:
    """All (flight, k >= 1) pairs of a list of flights, packed for fast random batches."""
    def __init__(self, flights):
        self.frames = np.concatenate([f['frames'] for f in flights])                  # (sum n, 120, 160)
        starts = np.cumsum([0] + [len(f['frames']) for f in flights])[:-1]
        cur, imu, vel, rot, fx = [], [], [], [], []
        for f, s in zip(flights, starts):
            n = len(f['frames'])
            cur.append(s + np.arange(1, n))
            imu.append(np.concatenate([f['imu'][:-1], f['imu'][1:]], 1))             # (n-1, 20, 6)
            vel.append(f['vel']); rot.append(f['rot']); fx.append(np.full(n - 1, f['fx'], np.float32))
        self.cur = np.concatenate(cur); self.imu = np.concatenate(imu)
        self.vel = np.concatenate(vel); self.rot = np.concatenate(rot); self.fx = np.concatenate(fx)
        self.bounds = np.cumsum([0] + [len(f['frames']) - 1 for f in flights])         # pair ranges per flight

    def window_starts(self, W):
        """Pair indices s such that s .. s+W-1 lie in one flight."""
        return np.concatenate([np.arange(a, b - W + 1) for a, b in zip(self.bounds[:-1], self.bounds[1:])])

    def windows(self, starts, W):
        """Consecutive pairs, window-major: arrays of length len(starts) * W."""
        return self.batch((starts[:, None] + np.arange(W)[None]).ravel())

    def __len__(self):
        return len(self.cur)

    def batch(self, idx):
        c = self.cur[idx]
        img = np.stack([self.frames[c - 1], self.frames[c]], 1)                         # (B, 2, 120, 160)
        return img, self.imu[idx], self.fx[idx], self.vel[idx], self.rot[idx]
