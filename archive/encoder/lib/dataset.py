"""enc/lib/dataset.py (owner: encdata) -- THE loader of the visual-encoder project. Spec: enc/FORMAT.md.

    import sys; sys.path[:0] = ['/var/tmp/realism-94445/enc/pydeps', '/var/tmp/realism-94445/enc/lib']   # pydeps first (numpy fix)
    from dataset import make_loader, CLASSES, NUM_CLASSES, IGNORE, SKY, DOMAINS, AVAIL
    train = make_loader('smoke', split='train', size=(240, 320), batch_size=32, balance='domain', aug='full', workers=8)
    for batch in train: ...            # dict of tensors, see FORMAT.md "Loader output"
    real = make_loader('real', split='train', size=(240, 320), batch_size=32, aug='light')   # unlabelled grey real pairs

One sample = frame pair (i0, i1 = i0 + gap) or triple (+ i2 = i0 + 2 gap) from one 5-frame clip, labels for frame i0.
"""
import json, os, sys, math, glob
from pathlib import Path

_PYDEPS = '/var/tmp/realism-94445/enc/pydeps'
if 'numpy' not in sys.modules and _PYDEPS not in sys.path and os.path.isdir(_PYDEPS + '/numpy'):
    sys.path.insert(0, _PYDEPS)
import numpy as np


def _numpy_is_sane():
    def f():
        a = np.ones((300, 400), np.float64) * 5
        b = np.ones((300, 400), np.float32)
        c = a - b
        return float(a.max()) == 5.0 and float(c.max()) == 4.0
    return f()


if not _numpy_is_sane():
    raise RuntimeError(f"numpy {np.__version__} on Python {sys.version.split()[0]} silently overwrites operands of 'a - b' on large "
                       f"local arrays (temporary-elision bug). Put {_PYDEPS} FIRST on PYTHONPATH (numpy 2.3.5) before importing "
                       f"numpy/torch:  source /var/tmp/realism-94445/enc/tools/env.sh")

import cv2
import torch
from torch.utils.data import Dataset, DataLoader, Sampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shardio as S
import taxonomy as TX
from taxonomy import CLASSES, NUM_CLASSES, IGNORE, SKY
from shardio import FLOW_VALID, FLOW_MISS, FLOW_BEHIND, FLOW_OUT_OF_FRAME, FLOW_OCCLUDED, FLOW_NOLABEL

cv2.setNumThreads(0)
DATA = Path(os.environ.get('ENC_DATA', '/var/tmp/realism-94445/enc/data'))
DOMAINS = ['room', 'warehouse', 'forest', 'real']
AVAIL = ['depth', 'normals', 'flow', 'fstat', 'sem', 'inst', 'pose', 'gravity', 'metric']     # order of batch['avail'] columns
SPLITS = ['train', 'val', 'test', 'heldout']


def load_index(name):
    """index name ('smoke', 'main', 'real', ...) or path -> dict(entries=[...], sources=[...], ...)."""
    p = Path(name) if str(name).endswith('.json') else DATA / 'index' / f'{name}.json'
    idx = json.loads(p.read_text())
    idx['path'] = str(p)
    return idx


def class_table(name='main'):
    """{'classes': CLASSES, 'pixel_share': {domain: [share per class]}, 'counts': ...} written by tools/build_index.py."""
    return load_index(name).get('class_table', {})


# ---------------------------------------------------------------------------------------------------------------------------
# geometry of crop + resize.  A crop window (x0, y0, wc, hc) of the source (pixel edges, i.e. it covers pixel centres
# x0 .. x0 + wc - 1) is resampled to (W, H): u' = (u - x0 + 0.5) * W / wc - 0.5.
def _crop_K(K, win, out_wh):
    x0, y0, wc, hc = win
    sx, sy = out_wh[0] / wc, out_wh[1] / hc
    return np.array([K[0] * sx, K[1] * sy, (K[2] - x0 + 0.5) * sx - 0.5, (K[3] - y0 + 0.5) * sy - 0.5], np.float32)


def _nearest_idx(win, out_wh):
    x0, y0, wc, hc = win
    W, H = out_wh
    xs = np.clip(np.floor((np.arange(W) + 0.5) * wc / W + x0).astype(np.int64), 0, None)
    ys = np.clip(np.floor((np.arange(H) + 0.5) * hc / H + y0).astype(np.int64), 0, None)
    return ys[:, None], xs[None, :]


def _resize_img(img, win, out_wh):
    x0, y0, wc, hc = win
    c = img[y0:y0 + hc, x0:x0 + wc]
    if (wc, hc) == tuple(out_wh):
        return c
    return cv2.resize(c, tuple(out_wh), interpolation=cv2.INTER_AREA if wc >= out_wh[0] else cv2.INTER_LINEAR)


# ---------------------------------------------------------------------------------------------------------------------------
# photometric + sensor-layer augmentation, applied consistently to all frames of a sample (shared lens / exposure / tone
# parameters; independent noise per frame; small exposure change between frames). Images: float32 RGB in [0, 1], sRGB-like.
class PhotoAug:
    def __init__(self, level='full'):
        self.level = level

    def sample(self, rng, n_frames, real=False):
        if self.level == 'none':
            return None
        full = self.level == 'full' and not real
        p = dict(real=real)
        p['gain'] = float(np.exp(rng.uniform(-0.5, 0.5))) if full else float(np.exp(rng.uniform(-0.15, 0.15)))
        # frame-to-frame exposure: small drift, and an auto-exposure step with probability 0.1 (sensor7: discrete AE jumps)
        d = rng.normal(0, 0.02, n_frames)
        if full and rng.random() < 0.10:
            d[rng.integers(1, n_frames):] += rng.choice([-1, 1]) * rng.uniform(0.12, 0.40)
        p['dgain'] = np.exp(d - d[0])
        p['gamma'] = float(np.exp(rng.uniform(-0.3, 0.3))) if full else float(np.exp(rng.uniform(-0.1, 0.1)))   # tone curve
        p['wb'] = np.exp(rng.normal(0, 0.06, 3)).astype(np.float32) if full else np.ones(3, np.float32)
        p['sat'] = float(rng.uniform(0.6, 1.3)) if full else 1.0
        p['blur'] = float(rng.uniform(0.0, 0.9)) if (full and rng.random() < 0.7) else 0.0        # optics / MTF sigma, px
        p['vig'] = float(rng.uniform(0.0, 0.30)) if full else 0.0
        p['well'] = float(rng.uniform(3000, 14000)) if full else 0.0                              # full well (shot noise)
        p['read'] = float(rng.uniform(0.002, 0.012)) if full else 0.0                             # read noise (fraction of full scale)
        p['seeds'] = rng.integers(0, 2 ** 31, n_frames)
        return p

    def apply(self, img, p, k, mb=None):
        """img uint8 (H, W, 3) -> float32 (H, W, 3) in [0, 1]. mb = (flow (H, W, 2) px per exposure, taps): motion blur."""
        if p is None:
            x = img.astype(np.float32) * (1.0 / 255.0)
            return x if mb is None else np.power(_motion_blur(np.power(x, 2.2), *mb), 1 / 2.2).astype(np.float32)
        if p['real']:      # real frames already carry a sensor: only a mild gain / tone change
            lut = np.clip(np.power(np.clip(np.arange(256, dtype=np.float32) / 255.0 * (p['gain'] * p['dgain'][k]), 0, 1), p['gamma']), 0, 1).astype(np.float32)
            return lut[img]
        lin = _LIN_LUT[img]
        if p['blur'] > 0.15:
            lin = cv2.GaussianBlur(lin, (0, 0), p['blur'])
        if mb is not None:
            lin = _motion_blur(lin, *mb)
        if p['sat'] != 1.0 or p['wb'][0] != 1.0:
            g = lin.mean(-1, keepdims=True)
            lin = (g + (lin - g) * np.float32(p['sat'])) * p['wb']
        gain = np.float32(p['gain'] * p['dgain'][k])
        if p['vig'] > 0:
            h, w = lin.shape[:2]
            yy = ((np.arange(h, dtype=np.float32) - (h - 1) / 2) ** 2)[:, None]; xx = ((np.arange(w, dtype=np.float32) - (w - 1) / 2) ** 2)[None, :]
            r2 = (xx + yy) / np.float32(((w - 1) / 2) ** 2 + ((h - 1) / 2) ** 2)
            lin = lin * ((1.0 - np.float32(p['vig']) * r2) * gain)[..., None]
        else:
            lin = lin * gain
        np.clip(lin, 0, 1, out=lin)
        if p['well'] > 0:
            r = np.random.default_rng(int(p['seeds'][k]))
            sigma = np.sqrt(lin * np.float32(1.0 / p['well']) + np.float32(p['read'] ** 2))
            lin = lin + r.standard_normal(lin.shape, dtype=np.float32) * sigma
            np.clip(lin, 0, 1, out=lin)
        # tone curve + 8-bit quantisation through a 4096-entry table (error < 1/2 grey level even in the shadows: sqrt-spaced index)
        e = p['gamma'] / 2.2
        table = (np.rint(np.power((np.arange(4097, dtype=np.float32) / 4096.0) ** 2, e) * 255.0) / 255.0).astype(np.float32)
        return table[np.rint(np.sqrt(lin) * 4096.0).astype(np.int32)]


_LIN_LUT = np.power(np.arange(256, dtype=np.float32) / 255.0, 2.2).astype(np.float32)


def _motion_blur(lin, flow, taps=7):
    """Box exposure along the per-pixel image motion: mean of `taps` samples at x + s * flow, s uniform in [-1/2, 1/2]
    (centred on the frame instant, so the geometric labels stay valid). lin float32 (H, W, 3) linear light."""
    h, w = lin.shape[:2]
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    acc = np.zeros_like(lin)
    for s in (np.arange(taps, dtype=np.float32) + 0.5) / taps - 0.5:
        acc += cv2.remap(lin, uu + s * flow[..., 0], vv + s * flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return acc * np.float32(1.0 / taps)


# ---------------------------------------------------------------------------------------------------------------------------
class EncDataset(Dataset):
    """Items are (clip, i0, gap). See make_loader for the arguments."""

    def __init__(self, index='smoke', split='train', domains=None, sources=None, size=(240, 320), gaps=(1, 2, 4), triple=False,
                 aug='none', crop_scale=(1.0, 1.0), grey_p=0.0, reverse_p=0.0, flow='auto', normals='renderer', seed=0,
                 include_heldout=False, max_clips=None, mblur_p=0.0, mblur_ms=(0.0, 50.0)):
        self.mblur_p, self.mblur_ms = float(mblur_p), tuple(mblur_ms)
        idx = load_index(index) if isinstance(index, (str, Path)) else index
        self.root = Path(idx.get('root', DATA))
        splits = [split] if isinstance(split, str) else list(split)
        ent = [e for e in idx['entries'] if (e['split'] in splits or (include_heldout and e['split'] == 'heldout'))
               and (domains is None or e['domain'] in domains) and (sources is None or e['source'] in sources)]
        if max_clips:
            ent = ent[:: max(1, len(ent) // max_clips)][:max_clips]
        self.entries = ent
        self.sources = idx['sources']
        self.H, self.W = size
        self.gaps, self.triple = tuple(gaps), triple
        self.aug = PhotoAug(aug); self.crop_scale = crop_scale; self.grey_p = grey_p; self.reverse_p = reverse_p
        self.flow_mode, self.normals_mode, self.seed = flow, normals, seed
        items = []
        for ci, e in enumerate(ent):
            for g in self.gaps:
                if e.get('gaps') and g not in e['gaps']:      # sources with a long frame period (TartanAir, 10 Hz) offer gap 1 only
                    continue
                span = g * (2 if triple else 1)
                for i0 in range(e['n'] - span):
                    items.append((ci, i0, g))
        self.items = items
        self._shards = {}; self._luts = {}; self.epoch = 0

    def __len__(self):
        return len(self.items)

    def __getstate__(self):          # workers (forkserver / spawn) get a copy without open shard handles
        d = dict(self.__dict__); d['_shards'] = {}
        return d

    def weights(self, balance='domain', class_boost=True):
        """Per-item sampling weights: equal total mass per domain ('domain') or per source ('source'), times the clip
        weight from the index (rare classes / strong motion; 1 if class_boost is False)."""
        key = {'domain': 'domain', 'source': 'source'}.get(balance)
        cw = np.array([(self.entries[ci].get('w', 1.0) if class_boost else 1.0) for ci, _, _ in self.items], np.float64)
        if key:
            groups = np.array([self.entries[ci][key] for ci, _, _ in self.items])
            for g in np.unique(groups):
                m = groups == g
                cw[m] /= cw[m].sum()
        return cw / cw.sum()

    def _shard(self, rel):
        sh = self._shards.get(rel)
        if sh is None:
            if len(self._shards) > 64:
                k = next(iter(self._shards)); self._shards.pop(k).close()
            sh = self._shards[rel] = S.Shard(self.root / rel)
        return sh

    def _lut(self, rel, rec):
        key = (rec['source'], rec.get('sem_taxonomy', ''), len(rec.get('sem_names', {})), rec['scene'] if rec.get('sem_taxonomy') == 'glb-material' else '')
        lut = self._luts.get(key)
        if lut is None:
            lut = self._luts[key] = TX.make_lut(rec.get('sem_names', {}), rec['source'])
        return lut

    def __getitem__(self, i):
        ci, i0, gap = self.items[i]
        e = self.entries[ci]
        rng = np.random.default_rng([self.seed, self.epoch, i]) if self.aug.level != 'none' or self.crop_scale != (1.0, 1.0) or self.grey_p > 0 or self.reverse_p > 0 \
            else np.random.default_rng([self.seed, i])
        sh = self._shard(e['shard']); c = e['clip']; rec = sh.clips[c]
        av = rec['avail']
        frames = [i0, i0 + gap] + ([i0 + 2 * gap] if self.triple else [])
        if self.reverse_p > 0 and rng.random() < self.reverse_p:
            frames = frames[::-1]
        f0, f1 = frames[0], frames[1]
        Ws, Hs = rec['size']
        W, H = self.W, self.H
        # ---- crop window (same for all frames): zoom z >= 1 keeps the output aspect ratio
        z = float(np.exp(rng.uniform(math.log(self.crop_scale[0]), math.log(self.crop_scale[1])))) if self.crop_scale[1] > self.crop_scale[0] else self.crop_scale[0]
        asp = W / H
        wc = min(Ws, int(round(Hs * asp))); hc = min(Hs, int(round(Ws / asp)))
        wc, hc = max(8, int(round(wc / z))), max(8, int(round(hc / z)))
        if self.crop_scale[1] > self.crop_scale[0]:
            x0 = int(rng.integers(0, Ws - wc + 1)); y0 = int(rng.integers(0, Hs - hc + 1))
        else:
            x0, y0 = (Ws - wc) // 2, (Hs - hc) // 2
        win = (x0, y0, wc, hc)
        ident = win == (0, 0, Ws, Hs) and (W, H) == (Ws, Hs)
        sx, sy = W / wc, H / hc
        ys, xs = _nearest_idx(win, (W, H))
        pick = (lambda a: a) if ident else (lambda a: a[ys, xs])
        # ---- images
        real = rec['domain'] == 'real'
        pp = self.aug.sample(rng, len(frames), real)
        grey = bool(rec.get('grey', 0))
        to_grey = (not grey) and self.grey_p > 0 and rng.random() < self.grey_p
        grey_mode = int(rng.integers(0, 2))     # 0: green channel, 1: luma
        out = {}
        Ks = [_crop_K(rec['K'][f], win, (W, H)) for f in frames]
        out['K'] = torch.from_numpy(np.stack(Ks))                                     # (n_frames, 4): fx, fy, cx, cy
        # ---- pose
        T = [np.eye(4)] * len(frames)
        if av.get('pose'):
            Tw = [np.vstack([np.array(rec['T_w_c'][f], np.float64).reshape(3, 4), [0, 0, 0, 1]]) for f in frames]
            T = [np.linalg.inv(Tw[k]) @ Tw[0] for k in range(len(frames))]
        out['T_1_0'] = torch.from_numpy(T[1].astype(np.float32))
        if self.triple:
            out['T_2_0'] = torch.from_numpy(T[2].astype(np.float32))
        g = np.array(rec['gravity'][f0], np.float32) if av.get('gravity') else np.zeros(3, np.float32)
        out['gravity'] = torch.from_numpy(g)
        # ---- labels of frame f0 (decoded at the stored resolution, then nearest-sampled through the crop/resize)
        depth = sh.get(c, 'depth', f0) if av.get('depth') else None
        nv = None
        if av.get('normals'):
            n_full, nv_full = sh.get(c, 'normals', f0)
            if self.normals_mode == 'geo' and depth is not None:
                n_full, nv_full = S.normals_from_depth(depth, rec['K'][f0])
        sem_u = None
        if av.get('sem'):
            sem_u = self._lut(e['shard'], rec)[sh.get(c, 'sem', f0)]
            if (sem_u == TX.STAGE).any():
                if av.get('normals') and av.get('gravity'):
                    sem_u = TX.resolve_stage(sem_u, n_full, nv_full, g)
                elif depth is not None and av.get('gravity'):            # no stored normals (TartanAir): normals from depth, for this purpose only
                    n_geo, nv_geo = S.normals_from_depth(depth, rec['K'][f0])
                    sem_u = TX.resolve_stage(sem_u, n_geo, nv_geo, g)
                else:
                    sem_u = np.where(sem_u == TX.STAGE, IGNORE, sem_u)
        zero = lambda dt=np.float32, *sh_: np.zeros((H, W) + sh_, dt)
        out['depth'] = torch.from_numpy(np.ascontiguousarray(pick(depth))[None] if depth is not None else zero()[None])
        if av.get('normals'):
            out['normals'] = torch.from_numpy(np.ascontiguousarray(pick(n_full).transpose(2, 0, 1)))
            out['normals_valid'] = torch.from_numpy(np.ascontiguousarray(pick(nv_full)))
        else:
            out['normals'] = torch.zeros(3, H, W); out['normals_valid'] = torch.zeros(H, W, dtype=torch.bool)
        out['sem'] = torch.from_numpy(np.ascontiguousarray(pick(sem_u)).astype(np.int64)) if sem_u is not None else torch.full((H, W), IGNORE, dtype=torch.int64)
        out['inst'] = torch.from_numpy(np.ascontiguousarray(pick(sh.get(c, 'inst', f0))).astype(np.int64)) if av.get('inst') else torch.zeros(H, W, dtype=torch.int64)
        # ---- flow f0 -> f1
        flow = fst = None; exact = False
        if av.get('flow') and f1 == f0 + 1 and self.flow_mode != 'derived' and sh.has(c, 'flow', f0):
            flow, fst = sh.get(c, 'flow', f0), sh.get(c, 'fstat', f0); exact = rec.get('flow_src') == 'renderer'
        elif av.get('depth') and av.get('pose') and rec.get('static', 1):
            d1 = sh.get(c, 'depth', f1)
            flow, fst = S.flow_from_depth(depth, rec['K'][f0], rec['K'][f1], T[1], d1)
        if flow is not None:
            if not ident:
                flow = flow[ys, xs] * np.array([sx, sy], np.float32); fst = fst[ys, xs].copy()
                uu, vv = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
                u1, v1 = uu + flow[..., 0], vv + flow[..., 1]
                oof = (u1 < -0.5) | (u1 > W - 0.5) | (v1 < -0.5) | (v1 > H - 0.5)
                inside = ~oof
                fst[oof & ((fst == FLOW_VALID) | (fst == FLOW_OCCLUDED))] = FLOW_OUT_OF_FRAME
                # a point that left the full frame may still be inside nothing: it stays OUT_OF_FRAME; one that was out of the
                # full frame cannot be inside the crop (the crop is a sub-window), so no status is upgraded
            out['flow'] = torch.from_numpy(np.ascontiguousarray(flow.transpose(2, 0, 1)).astype(np.float32))
            out['fstat'] = torch.from_numpy(np.ascontiguousarray(fst).astype(np.int64))
        else:
            out['flow'] = torch.zeros(2, H, W); out['fstat'] = torch.full((H, W), FLOW_NOLABEL, dtype=torch.int64)
        # ---- images (after the flow: optional motion blur uses the pair's image motion; mblur_p = 0 draws no extra random numbers)
        mb = None
        mbp = getattr(self, 'mblur_p', 0.0)   # objects pickled by an older dataset.py (running trainers) have no mblur_p
        if mbp > 0:
            out['mblur_ms'] = 0.0
        if mbp > 0 and flow is not None and not real and rng.random() < mbp:
            e_ms = float(rng.uniform(*getattr(self, 'mblur_ms', (0.0, 50.0)))); dt_pair = float(rec['dt'] * abs(frames[1] - frames[0]))
            f_exp = np.nan_to_num(flow.astype(np.float32)) * np.float32(min(1.0, e_ms * 1e-3 / dt_pair))
            mb = (f_exp, 7); out['mblur_ms'] = e_ms
        imgs = []
        for k, f in enumerate(frames):
            im = sh.get(c, 'rgb', f)
            if im.ndim == 2:
                im = np.repeat(im[..., None], 3, -1)
            im = im if ident else _resize_img(im, win, (W, H))
            x = self.aug.apply(im, pp, k, mb)
            if to_grey:
                g = x[..., 1] if grey_mode == 0 else (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2])
                x = np.repeat(g[..., None], 3, -1)
            imgs.append(torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))))
        for k, im in enumerate(imgs):
            out[f'img{k}'] = im
        a = dict(av); a['flow'] = int(flow is not None); a['fstat'] = int(flow is not None)
        out['avail'] = torch.tensor([bool(a.get(k, 0)) for k in AVAIL])
        out['domain'] = DOMAINS.index(rec['domain']); out['source'] = self.sources.index(rec['source'])
        out['heldout'] = int(e['split'] == 'heldout'); out['gap'] = int(frames[1] - frames[0]); out['dt'] = float(rec['dt'] * (frames[1] - frames[0]))
        out['grey'] = int(grey or to_grey); out['flow_exact'] = int(exact)
        out['scene'] = rec['scene']; out['clip'] = f"{e['shard']}#{c}:{f0}"
        return out


class EpochSampler(Sampler):
    """Weighted sampling with replacement (domain-balanced + class boost) or a plain shuffle; tells the dataset the epoch."""

    def __init__(self, dataset, weights=None, num_samples=None, shuffle=True, seed=0):
        self.ds, self.w, self.n, self.shuffle, self.seed, self.epoch = dataset, weights, num_samples or len(dataset), shuffle, seed, 0

    def __len__(self):
        return self.n

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch]); self.epoch += 1
        if self.w is not None:
            idx = rng.choice(len(self.ds), self.n, replace=True, p=self.w)
        elif self.shuffle:
            idx = rng.permutation(len(self.ds))[: self.n]
        else:
            idx = np.arange(self.n)
        return iter(idx.tolist())


def _worker_init(worker_id):
    info = torch.utils.data.get_worker_info()
    info.dataset._shards = {}
    cv2.setNumThreads(0)


def make_loader(index='smoke', split='train', domains=None, sources=None, size=(240, 320), batch_size=32, workers=8,
                balance=None, class_boost=True, gaps=(1, 2, 4), triple=False, aug=None, crop_scale=None, grey_p=None,
                reverse_p=0.0, flow='auto', normals='renderer', epoch_len=None, shuffle=None, seed=0, include_heldout=False,
                max_clips=None, drop_last=None, pin_memory=True, mblur_p=0.0, mblur_ms=(0.0, 50.0)):
    """DataLoader factory.
    index     index name under enc/data/index ('smoke', 'main', 'real') or a path
    split     'train' | 'val' | 'test' | 'heldout' (or a list); include_heldout adds the held-out sources
    domains   subset of DOMAINS; sources: subset of source names
    size      (H, W) of the output; any size, crop keeps the output aspect ratio, labels are resampled consistently
    balance   None | 'domain' | 'source': weighted sampling with replacement, equal mass per domain / source
    class_boost  multiply by the index's clip weight (rare classes, strong motion); only with balance
    gaps      frame gaps (in 20 Hz frames for rendered data) to draw pairs from; triple adds img2 / T_2_0 at 2 x gap
    aug       'none' | 'light' | 'full' (default: 'full' for train, 'none' otherwise): photometric + sensor layer, pair-consistent
    crop_scale (zmin, zmax) random zoom-in crop (default (1, 1.5) for train with aug, else (1, 1)); narrows the FOV
    grey_p    probability of replicating one channel (green or luma) into R=G=B (default 0.25 for train, 0 otherwise)
    reverse_p probability of swapping the pair order (flow then derived from depth + pose)
    flow      'auto' (renderer flow for gap 1, else derived from depth + pose) | 'derived'
    normals   'renderer' (stored) | 'geo' (from depth)
    epoch_len samples per epoch (default: dataset length)
    mblur_p   probability of motion blur (default 0 = off): box exposure U(mblur_ms) ms along the pair's image motion (flow f0->f1
              scaled by exposure / pair time, centred on the frame instant, labels unchanged); applied to every frame of the
              sample with the same field (approximation for img1); key 'mblur_ms' = exposure used (0 = none)
    """
    train = split == 'train' or (isinstance(split, (list, tuple)) and 'train' in split)
    aug = aug if aug is not None else ('full' if train else 'none')
    crop_scale = crop_scale if crop_scale is not None else ((1.0, 1.5) if (train and aug != 'none') else (1.0, 1.0))
    grey_p = grey_p if grey_p is not None else (0.25 if train else 0.0)
    ds = EncDataset(index, split, domains, sources, size, gaps, triple, aug, crop_scale, grey_p, reverse_p, flow, normals, seed, include_heldout, max_clips,
                    mblur_p, mblur_ms)
    if len(ds) == 0:
        raise ValueError(f'no samples for index={index} split={split} domains={domains} sources={sources}')
    shuffle = train if shuffle is None else shuffle
    w = ds.weights(balance, class_boost) if balance else None
    sampler = EpochSampler(ds, w, epoch_len, shuffle, seed)
    return DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=workers, pin_memory=pin_memory,
                      drop_last=train if drop_last is None else drop_last, worker_init_fn=_worker_init,
                      persistent_workers=workers > 0, prefetch_factor=4 if workers > 0 else None)


def make_real_loader(split='train', **kw):
    """Unlabelled grey real pairs (real2 DEV feeds only): avail has pose (+ gravity where known) but no dense labels."""
    kw.setdefault('aug', 'light'); kw.setdefault('grey_p', 0.0)
    return make_loader('real', split=split, **kw)


if __name__ == '__main__':
    import time
    name = sys.argv[1] if len(sys.argv) > 1 else 'smoke'
    dl = make_loader(name, 'train', size=(240, 320), batch_size=32, workers=8, balance='domain')
    t = time.time(); n = 0
    for b in dl:
        n += b['img0'].shape[0]
        if n >= 640:
            break
    print(f'{n / (time.time() - t):.0f} samples/s;', {k: (tuple(v.shape), str(v.dtype)) if torch.is_tensor(v) else type(v).__name__ for k, v in b.items()})
