"""Sequence data for the temporal teacher (owner: enctemporal). Uses enc/lib/dataset.py (EncDataset) for decoding/augmentation.

ClipDataset: one item = a whole 5-frame clip (gap 1) of the main index with dense labels for frames 0..T-2 (labels of frame k
  and flow k -> k+1 come from the pair loader item (k, k+1), drawn with the SAME random stream for every k, so crop window,
  photometric parameters, grey replication and motion blur are identical across the clip). Frame T-1 has an image only.
  Returns: img [T,3,H,W], K [T,4], T_k1_k [T-1,4,4] (X_{k+1} = T X_k), depth/normals/sem/flow/fstat/normals_valid of frames
  0..T-2, gravity [T,3] (last copied from the pose chain), avail [9], domain, source, dt (s per frame), grey.
FeedDataset: one item = a window of a long flight (feed folder: frames.g8, gt.f64 = T_c0_ck [x y z qx qy qz qw], imu.f64
  [t ax ay az gx gy gz], frame_times.f64, config.json with T_cam_imu). Returns img [L,3,H,W], K [L,4], pose T_c0_ck relative to
  the window start [L,4,4], gyro rotation R_ck_ck+1 integrated from the IMU [L-1,3,3], gravity in each camera frame [L,3]
  (from the mean specific force of the whole flight), dt [L-1], domain index.
"""
import json, math, os, sys
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
ENC = '/var/tmp/realism-94445/enc'
sys.path.insert(1, ENC + '/lib')
import dataset as D
import cv2


class ClipDataset(Dataset):
    def __init__(self, index, split='train', T=5, size=(240, 320), domains=('room', 'warehouse', 'forest'), seed=0, aug='full',
                 crop_scale=(1.0, 1.5), grey_p=0.25, mblur_p=0.3, mblur_ms=(0.0, 50.0), include_heldout=False, sources=None):
        self.ds = D.EncDataset(index, split, list(domains) if domains else None, sources, size, (1,), False, aug, crop_scale, grey_p, 0.0,
                               'auto', 'renderer', seed, include_heldout, None, mblur_p, mblur_ms)
        self.T = T
        self.clips = [ci for ci, e in enumerate(self.ds.entries) if e['n'] >= T and not (e.get('gaps') and 1 not in e['gaps'])]
        self.ds.items = [None] * len(self.clips)
        self.sources = self.ds.sources

    def __len__(self):
        return len(self.clips)

    def weights(self):
        """equal mass per domain, x clip weight"""
        doms = np.array([self.ds.entries[ci]['domain'] for ci in self.clips])
        w = np.array([self.ds.entries[ci].get('w', 1.0) for ci in self.clips], np.float64)
        for d in np.unique(doms):
            m = doms == d
            w[m] /= w[m].sum()
        return w / w.sum()

    def __getitem__(self, i):
        ci = self.clips[i]
        ps = []
        for k in range(self.T - 1):
            self.ds.items[i] = (ci, k, 1)
            ps.append(self.ds[i])
        out = {'img': torch.stack([p['img0'] for p in ps] + [ps[-1]['img1']]),
               'K': torch.cat([torch.stack([p['K'][0] for p in ps]), ps[-1]['K'][1:2]]),
               'T_k1_k': torch.stack([p['T_1_0'] for p in ps])}
        for k in ('depth', 'normals', 'normals_valid', 'sem', 'flow', 'fstat'):
            out[k] = torch.stack([p[k] for p in ps])
        g = torch.stack([p['gravity'] for p in ps])
        out['gravity'] = torch.cat([g, (ps[-1]['T_1_0'][:3, :3] @ g[-1]).unsqueeze(0)])
        out['avail'] = ps[0]['avail'] & torch.stack([p['avail'] for p in ps]).all(0)
        for k in ('domain', 'source', 'grey'):
            out[k] = ps[0][k]
        out['dt'] = float(ps[0]['dt'])
        out['mblur_ms'] = float(ps[0].get('mblur_ms', 0.0))
        return out


def _wi(worker_id):
    info = torch.utils.data.get_worker_info()
    ds = info.dataset
    if hasattr(ds, 'ds'):
        ds.ds._shards = {}
    cv2.setNumThreads(0)


class Sampler_(torch.utils.data.Sampler):
    def __init__(self, w, n, seed):
        self.w, self.n, self.seed, self.ep = w, n, seed, 0

    def __len__(self):
        return self.n

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.ep]); self.ep += 1
        return iter(rng.choice(len(self.w), self.n, p=self.w).tolist())


def clip_loader(index, split, bs, workers, seed=0, n=10 ** 7, **kw):
    ds = ClipDataset(index, split, seed=seed, **kw)
    return DataLoader(ds, batch_size=bs, sampler=Sampler_(ds.weights(), n, seed), num_workers=workers, pin_memory=True,
                      drop_last=True, worker_init_fn=_wi, persistent_workers=workers > 0, prefetch_factor=3 if workers else None)


# ------------------------------------------------------------------------------------------------------------- feeds
def quat_R(q):
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z); R[:, 0, 1] = 2 * (x * y - z * w); R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w); R[:, 1, 1] = 1 - 2 * (x * x + z * z); R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w); R[:, 2, 1] = 2 * (y * z + x * w); R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def _expm(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    a = w / th
    Kx = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx


class Flight:
    """one feed folder, loaded lazily; precomputes gyro rotations between frames and the gravity direction per frame"""
    def __init__(self, path, domain):
        self.path, self.domain = path, domain
        cj = json.load(open(os.path.join(path, 'config.json')))
        self.cfg = cj
        self.n = int(open(os.path.join(path, 'shape.txt')).read().split()[0])
        self.K = np.array([cj['fx'], cj['fy'], cj['cx'], cj['cy']], np.float32)
        gt = np.fromfile(os.path.join(path, 'gt.f64')).reshape(-1, 7)[:self.n]
        self.n = min(self.n, len(gt))
        self.R = quat_R(gt[:, 3:7]); self.p = gt[:, :3]          # T_c0_ck
        self.t = np.fromfile(os.path.join(path, 'frame_times.f64'))[:self.n]
        imu = np.fromfile(os.path.join(path, 'imu.f64')).reshape(-1, 7)
        Rci = np.array(cj['T_cam_imu'], np.float64)[:3, :3]
        # gyro rotation between consecutive frames (camera frame): R_ck_ck+1 = Rci * prod exp(w dt) * Rci^T
        self.Rg = np.repeat(np.eye(3)[None], self.n - 1, 0)
        ti = imu[:, 0]
        j = int(np.searchsorted(ti, self.t[0]))
        for k in range(self.n - 1):
            R = np.eye(3)
            t0 = self.t[k]
            while j < len(ti) and ti[j] <= self.t[k + 1]:
                dt_ = ti[j] - t0
                if dt_ > 0:
                    R = R @ _expm(imu[j, 4:7] * dt_)
                t0 = ti[j]; j += 1
            self.Rg[k] = Rci @ R @ Rci.T
        # gravity: mean specific force in c0 (accel rotated by the GT attitude at the nearest frame), down = -mean
        fi = np.clip(np.searchsorted(self.t, ti) - 1, 0, self.n - 1)
        f_c0 = np.einsum('nij,nj->ni', self.R[fi], imu[:, 1:4] @ Rci.T)
        g = -f_c0.mean(0); g /= np.linalg.norm(g)
        self.grav = np.einsum('nji,j->ni', self.R, g)            # gravity in each camera frame
        self.frames = None

    def frames_(self):
        if self.frames is None:
            H, W = self.cfg['height'], self.cfg['width']
            self.frames = np.memmap(os.path.join(self.path, 'frames.g8'), dtype=np.uint8, mode='r')[:self.n * H * W].reshape(self.n, H, W)
        return self.frames


def gyro_check(fl):
    """median angle (deg) between gyro-integrated and GT relative rotations"""
    Rgt = np.einsum('nji,njk->nik', fl.R[:-1], fl.R[1:])
    E = np.einsum('nji,njk->nik', fl.Rg, Rgt)
    ang = np.degrees(np.arccos(np.clip((np.trace(E, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    gang = np.degrees(np.arccos(np.clip((np.trace(Rgt, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    return float(np.median(ang)), float(np.median(gang))


class FeedDataset(Dataset):
    def __init__(self, flights, L=16, size=(240, 320), n=10 ** 7, seed=0, crop_scale=(1.0, 1.3), aug=True, stride=(1, 1)):
        self.fl = flights
        self.L, self.H, self.W, self.n, self.seed, self.cs, self.aug = L, size[0], size[1], n, seed, crop_scale, aug
        self.stride = stride
        self.ep = 0

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, i])
        f = self.fl[int(rng.integers(len(self.fl)))]
        s = int(rng.integers(self.stride[0], self.stride[1] + 1))
        span = (self.L - 1) * s
        a = int(rng.integers(0, f.n - span - 1))
        idx = np.arange(self.L) * s + a
        fr = f.frames_()
        Hs, Ws = fr.shape[1:]
        z = float(np.exp(rng.uniform(math.log(self.cs[0]), math.log(self.cs[1])))) if self.aug else 1.0
        wc, hc = int(round(Ws / z)), int(round(Hs / z))
        x0, y0 = (int(rng.integers(0, Ws - wc + 1)), int(rng.integers(0, Hs - hc + 1))) if self.aug else ((Ws - wc) // 2, (Hs - hc) // 2)
        sx, sy = self.W / wc, self.H / hc
        K = np.array([f.K[0] * sx, f.K[1] * sy, (f.K[2] - x0 + 0.5) * sx - 0.5, (f.K[3] - y0 + 0.5) * sy - 0.5], np.float32)
        gain = float(np.exp(rng.uniform(-0.3, 0.3))) if self.aug else 1.0
        gam = float(np.exp(rng.uniform(-0.15, 0.15))) if self.aug else 1.0
        lut = np.clip(np.power(np.clip(np.arange(256) / 255.0 * gain, 0, 1), gam), 0, 1).astype(np.float32)
        imgs = []
        for k in idx:
            im = np.ascontiguousarray(fr[k, y0:y0 + hc, x0:x0 + wc])
            if (wc, hc) != (self.W, self.H):
                im = cv2.resize(im, (self.W, self.H), interpolation=cv2.INTER_LINEAR if wc < self.W else cv2.INTER_AREA)
            imgs.append(lut[im])
        img = torch.from_numpy(np.stack(imgs)).unsqueeze(1).expand(-1, 3, -1, -1).contiguous()
        R0 = f.R[idx[0]]
        Rr = np.einsum('ji,njk->nik', R0, f.R[idx])                          # R_cs_ck
        pr = np.einsum('ji,nj->ni', R0, f.p[idx] - f.p[idx[0]])              # p of ck in cs
        P = np.repeat(np.eye(4)[None], self.L, 0); P[:, :3, :3] = Rr; P[:, :3, 3] = pr
        Rg = np.repeat(np.eye(3)[None], self.L - 1, 0)
        for k in range(self.L - 1):
            R = np.eye(3)
            for q in range(idx[k], idx[k + 1]):
                R = R @ f.Rg[q]
            Rg[k] = R
        return {'img': img, 'K': torch.from_numpy(np.repeat(K[None], self.L, 0)), 'pose': torch.from_numpy(P.astype(np.float32)),
                'gyro': torch.from_numpy(Rg.astype(np.float32)), 'gravity': torch.from_numpy(f.grav[idx].astype(np.float32)),
                'dt': torch.from_numpy(np.diff(f.t[idx]).astype(np.float32)), 'domain': D.DOMAINS.index(f.domain)}


def feed_loader(flights, L, bs, workers, seed=0, **kw):
    ds = FeedDataset(flights, L, seed=seed, **kw)
    return DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=True, drop_last=True, worker_init_fn=_wi,
                      persistent_workers=workers > 0, prefetch_factor=3 if workers else None)


TRAIN_FEEDS = {   # training-type long flights (none of them in the evaluation sets); real = the real-train flights of the index
    'room': ['/var/tmp/realism-94445/feedstore/train-hard', '/var/tmp/realism-94445/feedstore/train-med'],
    'warehouse': ['/var/tmp/realism-94445/s4/feeds/s4-warehouse'],
    'forest': ['/var/tmp/realism-94445/s4/feeds/s4-forest'],
    # real: UZH-FPV DEV recordings only (not in rdev2 / rsel2 / rtest2 / real2-dev / real2-test; coordinator leakage rule 19:35)
    'real': ['/var/tmp/realism-94445/real2/feeds/sets/real-uzh-dev'],
}


def train_flights():
    out = []
    for dom, roots in TRAIN_FEEDS.items():
        for r in roots:
            if os.path.exists(os.path.join(r, 'frames.g8')):
                out.append(Flight(r, dom))
            else:
                for d in sorted(os.listdir(r)):
                    if os.path.exists(os.path.join(r, d, 'frames.g8')):
                        out.append(Flight(os.path.join(r, d), dom))
    return out
