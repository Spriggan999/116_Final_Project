"""Frozen-embedding evaluation suite (owner: enctemporal).

    source /var/tmp/realism-94445/enc/tools/env.sh; cd /var/tmp/realism-94445/enc
    flock gpu.lock $PY temporal/embed_eval.py --ckpt ckpt/teacher-s-v3b/best.pt --out temporal/results/v3b

Probes on FROZEN encoder features (no fine-tuning of the encoder), each against a random-init encoder of the same architecture:
  global per-frame embedding g = [3x4 avg-pool of f16 (stride 16), mean of f32]           (2240 dims for teacher-s)
  dense per-cell embedding d  = [f8, up(f16), up(f32)] at stride 8 (30 x 40 cells)        (560 dims)
  motion  (pair):  rotation, unit translation direction, log speed |t|/dt     from [g1, g2, g2 - g1, K-features]
  gravity (frame): unit gravity direction in the camera frame                  from [g1, K-features]
  depth   (cell):  metric ln depth (cell mean of ln z)                         from [d, ray x, ray y, ln f]
  matching (no training): nearest-neighbour (cosine) of frame-1 cells in frame-2 cells -> end-point error vs GT flow, px
Two probe types: ridge (linear, lambda picked on a 10 % slice of the probe-train set) and a small MLP with Laplace sigma outputs.
Probe train = main TRAIN split (domain balanced, light aug, zoom crops) + real train pairs (pose only).
Tests: main VAL (scene-disjoint) per domain, HELDOUT sources per domain, real VAL (euroc V1_03, m3ed forest_01), each under
conditions clean / blur 25 ms / blur 50 ms / exposure x0.5 / x2 / noise / FOV crop 1.3x (probes trained on clean only).
Feeds (dev sets with triangulated GT depth, downstream/oracle/side_gt): per-flight depth scale bias and in-flight drift of the
depth probes and the v3b depth head (same statistics as downstream/tools/side_stats.py and checks/side_drift.py), and static-frame
embedding jitter. Reference: v3b supervised heads (pose, gravity, depth, flow) incl. sigma calibration.

A model enters through an Enc wrapper (pair(img1, img2, K) -> dense/global features of both frames [+ heads]); temporal models
supply their own wrapper (feeds then run sequentially with the recurrent state).
"""
import argparse, json, math, os, sys, time
ENC = '/var/tmp/realism-94445/enc'
sys.path.insert(0, ENC)
import lib  # noqa: F401
import numpy as np
assert tuple(int(v) for v in np.__version__.split('.')[:2]) >= (2, 3), 'source tools/env.sh'
import torch
import torch.nn as nn
import torch.nn.functional as F
from eval import load_model, amp_ctx
from lib.model import build_model, ray_map, local_corr
from lib.data_iface import prepare
from lib.adapter import _Named
from lib.losses import so3_log, so3_exp
sys.path.insert(1, ENC + '/lib')
import dataset as D

DEV = 'cuda'
H, W = 240, 320
SIDE_GT = ENC + '/downstream/oracle/side_gt'
FEED_SETS = ['r3-v7f-dev', 'r3-v8f-dev', 'real2-dev', 's3-dev', 's3-forest-dev', 's3-warehouse-dev', 'yaw-dev']
CONDS = ['clean', 'blur25', 'blur50', 'exp0.5', 'exp2', 'noise', 'fov1.3']


# ----------------------------------------------------------------------------------------------------------- feature wrappers
def kfeat(K):
    return torch.stack([torch.log(K[:, 0] / 150.0), K[:, 2] / W - 0.5, K[:, 3] / H - 0.5], 1)


def pyr_to_feats(f):
    f8 = f[1]
    up = lambda x: F.interpolate(x.float(), size=f8.shape[-2:], mode='bilinear', align_corners=False)
    d = torch.cat([f8.float(), up(f[2]), up(f[3])], 1)
    g = torch.cat([F.adaptive_avg_pool2d(f[2].float(), (3, 4)).flatten(1), f[3].float().mean((2, 3))], 1)
    return d, g


def corr_feat(d1, d2, r=3):
    """pair embedding for motion probes: local cosine correlation of the stride-8 cell embeddings (radius r cells = +-24 px),
    averaged over a 6x8 grid -> [B, (2r+1)^2 * 48]"""
    a, b = F.normalize(d1.float(), dim=1), F.normalize(d2.float(), dim=1)
    c = local_corr(a, b, r) * a.shape[1]
    return F.adaptive_avg_pool2d(c, (6, 8)).flatten(1)


class Enc:
    """frozen per-frame model (teacher-s style MultiTaskModel). heads=True: also run the supervised heads (reference)."""
    def __init__(self, model, cfg, name, heads):
        self.m, self.cfg, self.name, self.heads = model, cfg, name, heads

    @torch.no_grad()
    def pair(self, img1, img2, K):
        with amp_ctx(self.cfg):
            if self.heads:
                out = self.m(img1, img2, K, decode_frame2=False)
                f1, f2 = out['feats1'], out['feats2']
            else:
                out = None
                B = img1.shape[0]
                f = self.m.encode(torch.cat([img1, img2], 0))
                f1, f2 = [x[:B] for x in f], [x[B:] for x in f]
        d1, g1 = pyr_to_feats(f1)
        d2, g2 = pyr_to_feats(f2)
        return d1, g1, d2, g2, out

    @torch.no_grad()
    def feed_motion(self, frames, K, feed, bs=48):
        """v3b pair heads on consecutive pairs (k, k+1): velocity direction, ln speed (ln|t| - ln dt), gravity; last frame repeats"""
        t = np.fromfile(os.path.join(feed, 'frame_times.f64'))[:frames.shape[0]]
        n = frames.shape[0]
        V, S, G = [], [], []
        im = lambda ii: torch.from_numpy(np.stack([frames[i] for i in ii])).to(DEV).float().div(255).unsqueeze(1).expand(-1, 3, -1, -1).contiguous()
        for s in range(0, n - 1, bs):
            ii = list(range(s, min(s + bs, n - 1)))
            with amp_ctx(self.cfg):
                o = self.m(im(ii), im([i + 1 for i in ii]), K.expand(len(ii), 4), decode_frame2=False)
            V.append(o['pose_dir'].float().cpu()); G.append(o['gravity'].float().cpu())
            S.append((o['pose_logscale'].float().cpu() - torch.log(torch.from_numpy(np.diff(t)[ii]).float().clamp(min=1e-3))))
        V, S, G = torch.cat(V), torch.cat(S), torch.cat(G)
        return {'vdir': torch.cat([V, V[-1:]]).numpy(), 'lnspeed': torch.cat([S, S[-1:]]).numpy(), 'grav': torch.cat([G, G[-1:]]).numpy()}

    @torch.no_grad()
    def sequence(self, frames, K, fn, bs=48, feed=None):
        """frames uint8 numpy [N,H,W] (grey, replicated) -> calls fn(dense [b,C,30,40], global [b,G], head ln-depth [b,30,40] or None)
        per batch in order; returns the list of fn results. Per-frame model: no state."""
        res = []
        for s in range(0, frames.shape[0], bs):
            x = torch.from_numpy(np.ascontiguousarray(frames[s:s + bs])).to(DEV).float().div(255)
            x = x.unsqueeze(1).expand(-1, 3, -1, -1).contiguous() if x.dim() == 3 else x.permute(0, 3, 1, 2).contiguous()
            Kb = K.expand(x.shape[0], 4)
            hd = None
            with amp_ctx(self.cfg):
                if self.heads:
                    o = self.m.forward_single(x, Kb)
                    f = o['feats1']
                    hd = F.adaptive_avg_pool2d(torch.cat([o['depth_log'].float(), o['depth_logsig'].float()], 1), (30, 40))
                else:
                    f = self.m.encode(x)
            d, g = pyr_to_feats(f)
            res.append(fn(d, g, hd))
        return res


class TEnc:
    def feed_motion(self, frames, K, feed):
        m = self.last_motion
        return {k: torch.cat([x[k] for x in m]).numpy() for k in m[0]}


    """temporal teacher (temporal/tmodel.py). pair(): a 2-frame sequence [img1, img2] with the GT relative rotation as the gyro
    (state from these two frames only: a lower bound for the temporal model). sequence(): the whole flight in order with the
    state carried across frames and the feed's IMU-integrated gyro rotation."""
    def __init__(self, model, cfg, name):
        self.m, self.cfg, self.name, self.heads = model, cfg, name, True

    @torch.no_grad()
    def pair(self, img1, img2, K, R=None):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            img = torch.stack([img1, img2], 1)
            K2 = torch.stack([K, K], 1)
            fused, hs, _, _ = self.m.encode_seq(img, K2, R.unsqueeze(1) if R is not None else None)
            out = self.m.pairs(img, K2, fused, [0])
        d1, g1 = pyr_to_feats(fused[0])
        d2, g2 = pyr_to_feats(fused[1])
        return d1, g1, d2, g2, out

    @torch.no_grad()
    def sequence(self, frames, K, fn, bs=48, feed=None):
        sys.path.insert(0, ENC + '/temporal')
        import tdata
        Rg = torch.from_numpy(tdata.Flight(feed, 'x').Rg).float().to(DEV) if feed else None
        res, h, fp = [], None, None
        self.last_motion = []
        n = frames.shape[0]
        for s in range(0, n, bs):
            x = torch.from_numpy(np.ascontiguousarray(frames[s:s + bs])).to(DEV).float().div(255)
            x = x.unsqueeze(1).expand(-1, 3, -1, -1).contiguous() if x.dim() == 3 else x.permute(0, 3, 1, 2).contiguous()
            L = x.shape[0]
            img = x.unsqueeze(0)
            Ks = K.expand(L, 4).unsqueeze(0)
            rot = Rg[s:s + L - 1].unsqueeze(0) if Rg is not None and L > 1 else None
            rp = Rg[s - 1].unsqueeze(0) if (Rg is not None and s > 0) else None
            with torch.autocast('cuda', dtype=torch.bfloat16):
                fused, hs, h, fp = self.m.encode_seq(img, Ks, rot, None, h_init=h, rot_prev=rp, f_prev=fp)
                o = self.m.single(img, Ks, fused, list(range(L)))
                mo = self.m.motion_head(hs[0], Ks[0])
            self.last_motion.append({k: v.float().cpu() for k, v in mo.items()})
            hd = F.adaptive_avg_pool2d(torch.cat([o['depth_log'].float(), o['depth_logsig'].float()], 1), (30, 40))
            if getattr(self.m, 'cov', None) is not None:      # structured covariance: ls_rel, ls_abs, ls_scale, basis k (per cell)
                co = self.m.cov(o['dec_feat'], hs[0], Ks[0], img.shape[-2], img.shape[-1])
                cm = F.adaptive_avg_pool2d(torch.cat([co['ls_rel'], co['ls_abs'], co['basis']], 1).float(), (30, 40))
                lsc = co['ls_scale'].float().view(-1, 1, 1, 1).expand(-1, 1, 30, 40)
                hd = torch.cat([hd, cm[:, :2], lsc, cm[:, 2:]], 1)
            f = [torch.cat([fused[k][l] for k in range(L)], 0) for l in range(4)]
            d, g = pyr_to_feats(f)
            res.append(fn(d, g, hd))
        return res


# ----------------------------------------------------------------------------------------------------------- data
def loader(index, split, n, train, seed, bs=32, domains=None):
    kw = dict(size=(H, W), batch_size=bs, workers=5, seed=seed, gaps=(1, 2, 4), epoch_len=n, drop_last=False, domains=domains)
    if train:
        kw.update(balance='domain' if index != 'real' else None, aug='light', crop_scale=(1.0, 1.5), grey_p=0.25, shuffle=True)
    else:
        kw.update(balance='domain' if index != 'real' else None, class_boost=False, aug='none', crop_scale=(1.0, 1.0), grey_p=0.0,
                  shuffle=True)
    if split == 'heldout':
        kw['include_heldout'] = True
    return _Named(D.make_loader(index, split, **kw))


def get_batch(raw, cfg):
    dt = raw['dt'].float().abs().clamp(min=1e-3).to(DEV)
    b = prepare(raw, cfg, train=False)
    b['dt'] = dt
    return b


# ----------------------------------------------------------------------------------------------------------- perturbations
def _lin(x):
    return x.clamp(0, 1) ** 2.2


def _srgb(x):
    return (x.clamp(0, 1) ** (1 / 2.2) * 255).round() / 255


def motion_blur(img, field, taps=7):
    B = img.shape[0]
    yy, xx = torch.meshgrid(torch.arange(H, device=DEV, dtype=torch.float32), torch.arange(W, device=DEV, dtype=torch.float32), indexing='ij')
    lin = _lin(img)
    acc = 0
    for s in (torch.arange(taps, dtype=torch.float32) + 0.5) / taps - 0.5:
        gx = (xx + s * field[:, 0]) / (W - 1) * 2 - 1
        gy = (yy + s * field[:, 1]) / (H - 1) * 2 - 1
        acc = acc + F.grid_sample(lin, torch.stack([gx, gy], -1), mode='bilinear', padding_mode='border', align_corners=True)
    return _srgb(acc / taps)


def fov_crop(b, z):
    """centre zoom-in crop by z (narrower FOV): images bilinear, labels nearest, K and flow rescaled"""
    hc, wc = H / z, W / z
    y0, x0 = (H - hc) / 2, (W - wc) / 2
    yy, xx = torch.meshgrid(torch.arange(H, device=DEV, dtype=torch.float32), torch.arange(W, device=DEV, dtype=torch.float32), indexing='ij')
    u = (xx + 0.5) / z + x0 - 0.5
    v = (yy + 0.5) / z + y0 - 0.5
    grid = torch.stack([u / (W - 1) * 2 - 1, v / (H - 1) * 2 - 1], -1).unsqueeze(0).expand(b['img1'].shape[0], H, W, 2)
    o = dict(b)
    o['img1'] = F.grid_sample(b['img1'], grid, mode='bilinear', align_corners=True)
    o['img2'] = F.grid_sample(b['img2'], grid, mode='bilinear', align_corners=True)
    nn_ = lambda x: F.grid_sample(x.float(), grid, mode='nearest', align_corners=True)
    o['depth'] = nn_(b['depth'])
    o['flow'] = nn_(b['flow']) * z
    o['status'] = nn_(b['status'].unsqueeze(1))[:, 0].long()
    K = b['K'].clone()
    K[:, 0] *= z; K[:, 1] *= z
    K[:, 2] = (b['K'][:, 2] - x0 + 0.5) * z - 0.5
    K[:, 3] = (b['K'][:, 3] - y0 + 0.5) * z - 0.5
    o['K'] = K
    return o


def perturb(b, cond, field, gen):
    if cond == 'clean':
        return b
    if cond == 'fov1.3':
        return fov_crop(b, 1.3)
    o = dict(b)
    if cond.startswith('blur'):
        e = float(cond[4:]) * 1e-3
        f = field * (e / b['dt']).clamp(max=1.0).view(-1, 1, 1, 1)
        o['img1'], o['img2'] = motion_blur(b['img1'], f), motion_blur(b['img2'], f)
    elif cond.startswith('exp'):
        g = float(cond[3:])
        o['img1'], o['img2'] = _srgb(_lin(b['img1']) * g), _srgb(_lin(b['img2']) * g)
    elif cond == 'noise':
        def nz(x):
            l = _lin(x)
            s = torch.sqrt(l / 1500.0 + 0.015 ** 2)
            return _srgb(l + s * torch.randn(l.shape, generator=gen, device=DEV))
        o['img1'], o['img2'] = nz(b['img1']), nz(b['img2'])
    return o


# ----------------------------------------------------------------------------------------------------------- labels at cells
def cell_depth(depth):
    """ln depth cell mean over valid pixels (8x8 cells) [B,30,40] and valid-fraction"""
    v = (depth > 0).float()
    ld = torch.log(depth.clamp(min=1e-3)) * v
    s = F.avg_pool2d(ld, 8)[:, 0]
    c = F.avg_pool2d(v, 8)[:, 0]
    return s / c.clamp(min=1e-6), c


def cell_extras(K, B):
    r = ray_map(K.float(), 30, 40, H, W)
    return torch.cat([r[:, 0:1] / r[:, 2:3], r[:, 1:2] / r[:, 2:3], torch.log(K[:, 0] / 150.0).view(B, 1, 1, 1).expand(B, 1, 30, 40)], 1)


def pick_cells(valid, n, gen):
    """valid [B,30,40] bool -> index [B,n] (flattened), mask [B,n]"""
    B = valid.shape[0]
    sc = torch.rand(valid.shape, generator=gen, device=DEV) + valid.float() * 2
    idx = sc.flatten(1).topk(n, 1).indices
    return idx, valid.flatten(1).gather(1, idx)


def gather_cells(m, idx):
    """m [B,C,30,40] -> [B,n,C]"""
    B, C = m.shape[:2]
    return m.flatten(2).gather(2, idx.unsqueeze(1).expand(B, C, idx.shape[1])).transpose(1, 2)


def match_epe(d1, d2, b, gen, n=64):
    """nearest-neighbour cell matching with dense features; EPE (px) vs GT flow at VALID cell centres. returns [B] (nan if none)"""
    B = d1.shape[0]
    cy = torch.arange(30, device=DEV) * 8 + 4
    cx = torch.arange(40, device=DEV) * 8 + 4
    st = b['status'][:, cy][:, :, cx]
    fl = b['flow'][:, :, cy][:, :, :, cx]                                          # B,2,30,40
    gx = cx.view(1, 1, 40).float() + fl[:, 0]
    gy = cy.view(1, 30, 1).float() + fl[:, 1]
    ok = (st == 0) & (gx > 0) & (gx < W - 1) & (gy > 0) & (gy < H - 1) & b['avail']['flow'].view(B, 1, 1)
    idx, m = pick_cells(ok, n, gen)
    a = F.normalize(gather_cells(d1, idx), dim=-1)                                # B,n,C
    c = F.normalize(d2.flatten(2), dim=1)                                          # B,C,1200
    j = torch.einsum('bnc,bcm->bnm', a, c).argmax(-1)
    px, py = (j % 40) * 8 + 4, (j // 40) * 8 + 4
    tx, ty = gx.flatten(1).gather(1, idx), gy.flatten(1).gather(1, idx)
    e = torch.hypot(px.float() - tx, py.float() - ty)
    zero = torch.hypot(tx - ((idx % 40) * 8 + 4).float(), ty - ((idx // 40) * 8 + 4).float())
    cnt = m.sum(1)
    me = torch.where(cnt > 0, (e * m).sum(1) / cnt.clamp(min=1), torch.full_like(cnt, float('nan'), dtype=torch.float32))
    mz = torch.where(cnt > 0, (zero * m).sum(1) / cnt.clamp(min=1), torch.full_like(cnt, float('nan'), dtype=torch.float32))
    return me, mz


def angle_deg(a, b):
    return torch.rad2deg(torch.acos((F.normalize(a, dim=-1) * F.normalize(b, dim=-1)).sum(-1).clamp(-1, 1)))


def rot_err_deg(rv_pred, R_gt):
    Rp = so3_exp(rv_pred.float())
    return torch.rad2deg(so3_log(Rp.transpose(1, 2) @ R_gt.float()).norm(dim=1))


# ----------------------------------------------------------------------------------------------------------- probes
class Std:
    def __init__(self, x):
        self.m = x.mean(0, keepdim=True)
        self.s = x.std(0, keepdim=True).clamp(min=1e-4)

    def __call__(self, x):
        return (x - self.m) / self.s


def ridge(X, Y, val_frac=0.1, lams=(1e-1, 1, 10, 100, 1e3, 1e4, 1e5, 1e6)):
    """X [N,D] float (standardised), Y [N,k]. lambda picked on the last val_frac. returns (W, b)."""
    X, Y = X.double(), Y.double()
    n = X.shape[0]
    nv = max(1, int(n * val_frac))
    Xt, Yt, Xv, Yv = X[:-nv], Y[:-nv], X[-nv:], Y[-nv:]
    ym = Yt.mean(0, keepdim=True)
    A = Xt.T @ Xt
    c = Xt.T @ (Yt - ym)
    best = None
    I = torch.eye(A.shape[0], device=A.device, dtype=A.dtype)
    for lam in lams:
        Wt = torch.linalg.solve(A + lam * n * 1e-3 * I, c)
        e = ((Xv @ Wt + ym - Yv) ** 2).mean().item()
        if best is None or e < best[0]:
            best = (e, lam)
    lam = best[1]
    ym = Y.mean(0, keepdim=True)
    Wf = torch.linalg.solve(X.T @ X + lam * n * 1e-3 * I, X.T @ (Y - ym))
    return Wf.float(), ym.float(), lam


class MLP(nn.Module):
    def __init__(self, din, dout, hid=512, p_in=0.1, p=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(p_in), nn.Linear(din, hid), nn.GELU(), nn.Dropout(p), nn.Linear(hid, hid // 2), nn.GELU(),
                                 nn.Linear(hid // 2, dout))

    def forward(self, x):
        return self.net(x)


def train_mlp(din, dout, loss_fn, data, steps=4000, bs=512, lr=1e-3, wd=0.05, hid=512, seed=0, val_frac=0.1):
    """data: tuple of tensors (first = X) on GPU; loss_fn(out, *rest) -> per-sample loss [b]. Early stop on the last val_frac."""
    torch.manual_seed(seed)
    n = data[0].shape[0]
    nv = max(1, int(n * val_frac))
    net = MLP(din, dout, hid).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    g = torch.Generator(device=DEV); g.manual_seed(seed)
    best, best_sd = 1e9, None
    for it in range(steps):
        i = torch.randint(0, n - nv, (bs,), device=DEV, generator=g)
        net.train()
        loss = loss_fn(net(data[0][i]), *[d[i] for d in data[1:]]).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if (it + 1) % 250 == 0:
            net.eval()
            with torch.no_grad():
                lv = torch.cat([loss_fn(net(data[0][s:s + 4096]), *[d[s:s + 4096] for d in data[1:]])
                                for s in range(n - nv, n, 4096)]).mean().item()
            if lv < best:
                best, best_sd = lv, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_sd)
    return net.eval()


def lap(e, ls):
    return e / torch.exp(ls) + ls


def motion_loss(o, rv, td, ls_gt, mdir, msp, mpose):
    """o: [rot3, dir3, logspeed, ls_rot, ls_dir, ls_sp]"""
    er = (o[:, 0:3] - rv).norm(dim=1) * 57.3
    ed = torch.acos((F.normalize(o[:, 3:6], dim=1) * td).sum(1).clamp(-1 + 1e-6, 1 - 1e-6)) * 57.3
    es = (o[:, 6] - ls_gt).abs()
    ls = o[:, 7:10].clamp(-6, 6)
    return mpose * lap(er, ls[:, 0]) + mdir * lap(ed / 10, ls[:, 1]) + msp * lap(es * 5, ls[:, 2])


def grav_loss(o, gt, m):
    e = torch.acos((F.normalize(o[:, 0:3], dim=1) * gt).sum(1).clamp(-1 + 1e-6, 1 - 1e-6)) * 57.3
    return m * lap(e, o[:, 3].clamp(-6, 6))


def depth_loss(o, y):
    return lap((o[:, 0] - y).abs() * 5, o[:, 1].clamp(-6, 6))


# ----------------------------------------------------------------------------------------------------------- extraction
def collect_train(encs, cfg, n_lab, n_real, seed=0, n_cells=48):
    """clean probe-train features for each encoder: dict name -> dict of CPU tensors"""
    gen = torch.Generator(device=DEV); gen.manual_seed(seed)
    bank = {e.name: {k: [] for k in ('g1', 'g2', 'cf', 'cr')} for e in encs}
    lab = {k: [] for k in ('rv', 't', 'dt', 'grav', 'apose', 'agrav', 'K', 'dom')}
    for src, n in (('lab', n_lab), ('real', n_real)):
        dl = loader(cfg.data.index if src == 'lab' else 'real', 'train', n, True, seed + (0 if src == 'lab' else 1),
                    domains=['room', 'warehouse', 'forest'] if src == 'lab' else None)
        for raw in dl:
            b = get_batch(raw, cfg)
            B = b['img1'].shape[0]
            cy, cv = cell_depth(b['depth'])
            valid = (cv > 0.5) & b['avail']['metric'].view(B, 1, 1) & b['avail']['depth'].view(B, 1, 1)
            idx, m = pick_cells(valid, n_cells, gen)
            ex = cell_extras(b['K'], B)
            for e in encs:
                d1, g1, d2, g2, _ = e.pair(b['img1'], b['img2'], b['K'], **({'R': b['R']} if isinstance(e, TEnc) else {}))
                bk = bank[e.name]
                bk['g1'].append(g1.half().cpu()); bk['g2'].append(g2.half().cpu()); bk['cr'].append(corr_feat(d1, d2).half().cpu())
                if m.any():
                    cf = gather_cells(torch.cat([d1, ex], 1), idx)[m]
                    bk['cf'].append(cf.half().cpu())
                    if e is encs[0]:
                        lab.setdefault('celly', []).append(cy.flatten(1).gather(1, idx)[m].cpu())
            lab['rv'].append(so3_log(b['R'].float()).cpu()); lab['t'].append(b['t'].float().cpu()); lab['dt'].append(b['dt'].cpu())
            lab['grav'].append(b['gravity'].float().cpu()); lab['apose'].append(b['avail']['pose'].cpu())
            lab['agrav'].append(b['avail']['gravity'].cpu()); lab['K'].append(b['K'].float().cpu()); lab['dom'].append(b['domain'].cpu())
        print(f'[train] {src}: {sum(x.shape[0] for x in lab["rv"])} pairs', flush=True)
    for e in encs:
        bank[e.name] = {k: torch.cat(v) for k, v in bank[e.name].items() if v}
    lab = {k: torch.cat(v) for k, v in lab.items()}
    return bank, lab


def motion_targets(lab):
    tn = lab['t'].norm(dim=1)
    td = lab['t'] / tn.clamp(min=1e-9).unsqueeze(1)
    ls = torch.log(tn.clamp(min=1e-4) / lab['dt'])
    mpose = lab['apose'].float()
    mdir = mpose * (tn > 0.03).float()
    msp = mpose * (tn > 0.005).float()
    return td, ls, mpose, mdir, msp


def fit_probes(bank, lab):
    """-> dict of fitted probes per encoder"""
    td, ls, mpose, mdir, msp = motion_targets(lab)
    kf = kfeat(lab['K'])
    probes = {}
    for name, bk in bank.items():
        t0 = time.time()
        g1, g2 = bk['g1'].float().to(DEV), bk['g2'].float().to(DEV)
        sg = Std(torch.cat([g1, g2]))
        Xm = torch.cat([sg(g1), sg(g2), sg(g2) - sg(g1), kf.to(DEV)], 1)
        Xg = torch.cat([sg(g1), kf.to(DEV)], 1)
        P = {'sg': sg}
        # ridge
        G = lambda m: m.bool().to(DEV)
        mp, md, ms, mg = G(mpose), G(mdir), G(msp), G(lab['agrav'])
        P['r_rot'] = ridge(Xm[mp], lab['rv'].to(DEV)[mp])
        P['r_dir'] = ridge(Xm[md], td.to(DEV)[md])
        P['r_sp'] = ridge(Xm[ms], ls.to(DEV)[ms].unsqueeze(1))
        P['r_grav'] = ridge(Xg[mg], lab['grav'].to(DEV)[mg])
        # MLPs
        P['m_mot'] = train_mlp(Xm.shape[1], 10, motion_loss, (Xm, lab['rv'].to(DEV), td.to(DEV), ls.to(DEV), mdir.to(DEV), msp.to(DEV), mpose.to(DEV)))
        cr = bk['cr'].float().to(DEV)
        sc = Std(cr)
        Xc_ = torch.cat([sc(cr), kf.to(DEV)], 1)
        P['sc'] = sc
        P['x_rot'] = ridge(Xc_[mp], lab['rv'].to(DEV)[mp])
        P['x_dir'] = ridge(Xc_[md], td.to(DEV)[md])
        P['x_sp'] = ridge(Xc_[ms], ls.to(DEV)[ms].unsqueeze(1))
        P['y_mot'] = train_mlp(Xc_.shape[1], 10, motion_loss, (Xc_, lab['rv'].to(DEV), td.to(DEV), ls.to(DEV), mdir.to(DEV), msp.to(DEV), mpose.to(DEV)))
        del cr, Xc_
        P['m_grav'] = train_mlp(Xg.shape[1], 4, grav_loss, (Xg, lab['grav'].to(DEV), lab['agrav'].float().to(DEV)))
        # depth (cells)
        cf = bk['cf'].float().to(DEV)
        sd = Std(cf)
        Xc = sd(cf)
        y = lab['celly'].to(DEV)
        P['sd'] = sd
        P['r_depth'] = ridge(Xc, y.unsqueeze(1))
        P['m_depth'] = train_mlp(Xc.shape[1], 2, depth_loss, (Xc, y), hid=256, steps=4000, bs=2048)
        P['const'] = {'rv': lab['rv'][mpose.bool()].mean(0), 'dir': F.normalize(td[mdir.bool()].mean(0), dim=0),
                      'ls': ls[msp.bool()].median(), 'grav': F.normalize(lab['grav'][lab['agrav']].mean(0), dim=0), 'depth': y.median().cpu()}
        probes[name] = P
        print(f'[fit] {name}: {time.time() - t0:.0f} s; ridge lambdas rot {P["r_rot"][2]} dir {P["r_dir"][2]} sp {P["r_sp"][2]} '
              f'grav {P["r_grav"][2]} depth {P["r_depth"][2]}', flush=True)
        del g1, g2, Xm, Xg, cf, Xc
        torch.cuda.empty_cache()
    return probes


def apply_lin(p, X):
    Wt, ym, _ = p
    return X @ Wt + ym


@torch.no_grad()
def probe_pair(P, g1, g2, K, cr=None):
    sg = P['sg']
    kf = kfeat(K)
    Xm = torch.cat([sg(g1), sg(g2), sg(g2) - sg(g1), kf], 1)
    Xg = torch.cat([sg(g1), kf], 1)
    o = {'r_rot': apply_lin(P['r_rot'], Xm), 'r_dir': apply_lin(P['r_dir'], Xm), 'r_sp': apply_lin(P['r_sp'], Xm)[:, 0],
         'r_grav': apply_lin(P['r_grav'], Xg)}
    mm = P['m_mot'](Xm)
    o.update({'m_rot': mm[:, 0:3], 'm_dir': mm[:, 3:6], 'm_sp': mm[:, 6], 'm_ls': mm[:, 7:10].clamp(-6, 6)})
    if cr is not None:
        Xc_ = torch.cat([P['sc'](cr), kf], 1)
        o.update({'x_rot': apply_lin(P['x_rot'], Xc_), 'x_dir': apply_lin(P['x_dir'], Xc_), 'x_sp': apply_lin(P['x_sp'], Xc_)[:, 0]})
        yy = P['y_mot'](Xc_)
        o.update({'y_rot': yy[:, 0:3], 'y_dir': yy[:, 3:6], 'y_sp': yy[:, 6], 'y_ls': yy[:, 7:10].clamp(-6, 6)})
    mg = P['m_grav'](Xg)
    o.update({'m_grav': mg[:, 0:3], 'm_gls': mg[:, 3].clamp(-6, 6)})
    return o


@torch.no_grad()
def probe_depth_map(P, dmap, ex):
    """dmap [B,C,30,40] + extras -> (ridge ln depth, mlp ln depth, mlp ln sigma) [B,30,40]"""
    B = dmap.shape[0]
    X = P['sd'](torch.cat([dmap.float(), ex], 1).flatten(2).transpose(1, 2).reshape(-1, dmap.shape[1] + 3))
    r = apply_lin(P['r_depth'], X)[:, 0].view(B, 30, 40)
    m = P['m_depth'](X).view(B, 30, 40, 2)
    return r, m[..., 0], m[..., 1].clamp(-6, 6) - math.log(5)


def pack_probes(probes):
    """plain tensors/dicts only (loadable with weights_only=True)"""
    out = {}
    for en, P in probes.items():
        q = {}
        for k, v in P.items():
            if isinstance(v, MLP):
                q[k] = {'kind': 'mlp', 'din': v.net[1].in_features, 'hid': v.net[1].out_features, 'dout': v.net[-1].out_features,
                        'sd': {a: b.cpu() for a, b in v.state_dict().items()}}
            elif isinstance(v, Std):
                q[k] = {'kind': 'std', 'm': v.m.cpu(), 's': v.s.cpu()}
            elif isinstance(v, tuple):
                q[k] = {'kind': 'ridge', 'W': v[0].cpu(), 'b': v[1].cpu(), 'lam': float(v[2])}
            else:
                q[k] = {'kind': 'const', **{a: (b.cpu() if torch.is_tensor(b) else b) for a, b in v.items()}}
        out[en] = q
    return out


def unpack_probes(d):
    probes = {}
    for en, q in d.items():
        P = {}
        for k, v in q.items():
            if v['kind'] == 'mlp':
                m = MLP(v['din'], v['dout'], v['hid']).to(DEV); m.load_state_dict(v['sd']); P[k] = m.eval()
            elif v['kind'] == 'std':
                s_ = Std.__new__(Std); s_.m, s_.s = v['m'].to(DEV), v['s'].to(DEV); P[k] = s_
            elif v['kind'] == 'ridge':
                P[k] = (v['W'].to(DEV), v['b'].to(DEV), v['lam'])
            else:
                P[k] = {a: b for a, b in v.items() if a != 'kind'}
        probes[en] = P
    return probes


# ----------------------------------------------------------------------------------------------------------- test
def test_sets(cfg, n_val, n_ho, n_real):
    return [('val', cfg.data.index, 'val', n_val, ['room', 'warehouse', 'forest']),
            ('ho', cfg.data.index, 'heldout', n_ho, ['room', 'warehouse', 'forest']),
            ('real', 'real', 'val', n_real, None)]


@torch.no_grad()
def run_tests(encs, probes, cfg, sets, ref, seed=1):
    """per (encoder, condition): list of per-sample records (numpy arrays). ref = Enc with heads (provides the blur field)."""
    gen = torch.Generator(device=DEV); gen.manual_seed(seed)
    rec = {}
    for tag, index, split, n, doms in sets:
        dl = loader(index, split, n, False, 0, domains=doms)
        for raw in dl:
            b0 = get_batch(raw, cfg)
            B = b0['img1'].shape[0]
            # blur field: GT flow where available, else the reference model's flow on the clean pair
            _, _, _, _, oref = ref.pair(b0['img1'], b0['img2'], b0['K'])
            af = b0['avail']['flow'].view(B, 1, 1, 1)
            field = torch.where(af, b0['flow'], oref['flow'].float())
            for cond in CONDS:
                b = perturb(b0, cond, field, gen)
                tn = b['t'].norm(dim=1)
                td = b['t'] / tn.clamp(min=1e-9).unsqueeze(1)
                lsg = torch.log(tn.clamp(min=1e-4) / b['dt'])
                ap = b['avail']['pose']
                mdir, msp = ap & (tn > 0.03), ap & (tn > 0.005)
                ag = b['avail']['gravity']
                cy, cv = cell_depth(b['depth'])
                dvalid = (cv > 0.5) & (b['avail']['metric'] & b['avail']['depth']).view(B, 1, 1)
                ex = cell_extras(b['K'], B)
                dom = [f'{tag}/{cfg.data.domains[int(d)]}' if tag != 'real' else 'real' for d in b['domain'].tolist()]
                for e in encs:
                    d1, g1, d2, g2, out = e.pair(b['img1'], b['img2'], b['K'], **({'R': b['R']} if isinstance(e, TEnc) else {}))
                    P = probes[e.name]
                    o = probe_pair(P, g1, g2, b['K'], corr_feat(d1, d2))
                    r = {'set': np.array(dom), 'mdir': mdir.cpu().numpy(), 'msp': msp.cpu().numpy(), 'mpose': ap.cpu().numpy(),
                         'mgrav': ag.cpu().numpy()}
                    for k in ('r', 'm'):
                        r[f'{k}_rot'] = rot_err_deg(o[f'{k}_rot'], b['R']).cpu().numpy()
                        r[f'{k}_dir'] = angle_deg(o[f'{k}_dir'], td).cpu().numpy()
                        r[f'{k}_sp'] = (o[f'{k}_sp'] - lsg).abs().cpu().numpy()
                        r[f'{k}_grav'] = angle_deg(o[f'{k}_grav'], b['gravity']).cpu().numpy()
                    for k in ('x', 'y'):
                        r[f'{k}_rot'] = rot_err_deg(o[f'{k}_rot'], b['R']).cpu().numpy()
                        r[f'{k}_dir'] = angle_deg(o[f'{k}_dir'], td).cpu().numpy()
                        r[f'{k}_sp'] = (o[f'{k}_sp'] - lsg).abs().cpu().numpy()
                    r['y_sig_rot'] = torch.exp(o['y_ls'][:, 0]).cpu().numpy()
                    r['y_sig_dir'] = (torch.exp(o['y_ls'][:, 1]) * 10).cpu().numpy()
                    r['y_sig_sp'] = (torch.exp(o['y_ls'][:, 2]) / 5).cpu().numpy()
                    r['m_sig_rot'] = torch.exp(o['m_ls'][:, 0]).cpu().numpy()
                    r['m_sig_dir'] = (torch.exp(o['m_ls'][:, 1]) * 10).cpu().numpy()
                    r['m_sig_sp'] = (torch.exp(o['m_ls'][:, 2]) / 5).cpu().numpy()
                    r['m_sig_grav'] = torch.exp(o['m_gls']).cpu().numpy()
                    c = P['const']
                    r['c_rot'] = rot_err_deg(c['rv'].to(DEV).expand(B, 3), b['R']).cpu().numpy()
                    r['c_dir'] = angle_deg(c['dir'].to(DEV).expand(B, 3), td).cpu().numpy()
                    r['c_sp'] = (c['ls'].to(DEV) - lsg).abs().cpu().numpy()
                    r['c_grav'] = angle_deg(c['grav'].to(DEV).expand(B, 3), b['gravity']).cpu().numpy()
                    # depth probes: per image scale bias (median cell error), SI spread (MAD after bias), AbsRel
                    rd, md, ms = probe_depth_map(P, d1, ex)
                    preds = {'r_dep': rd, 'm_dep': md, 'c_dep': torch.full_like(rd, float(c['depth']))}
                    if out is not None:
                        preds['h_dep'] = F.adaptive_avg_pool2d(out['depth_log'].float(), (30, 40))[:, 0]
                    for k, pd in preds.items():
                        err = torch.where(dvalid, pd - cy, torch.full_like(cy, float('nan'))).flatten(1)
                        bias = err.nanmedian(1).values
                        r[f'{k}_bias'] = bias.cpu().numpy()
                        r[f'{k}_si'] = (err - bias.unsqueeze(1)).abs().nanmedian(1).values.cpu().numpy() * 1.4826
                        r[f'{k}_absrel'] = torch.expm1(err).abs().nanmean(1).cpu().numpy()
                    em = (md - cy).abs()
                    sg_ = torch.exp(ms)
                    r['m_dep_err_cal'] = torch.where(dvalid, em, torch.nan).nanmean((1, 2)).cpu().numpy()
                    r['m_dep_sig_cal'] = torch.where(dvalid, sg_, torch.nan).nanmean((1, 2)).cpu().numpy()
                    r['match'], r['match_zero'] = [x.cpu().numpy() for x in match_epe(d1, d2, b, gen)]
                    if out is not None:      # supervised heads (reference) + their sigmas
                        r['h_rot'] = rot_err_deg(out['pose_rot'], b['R']).cpu().numpy()
                        r['h_dir'] = angle_deg(out['pose_dir'], td).cpu().numpy()
                        r['h_sp'] = (out['pose_logscale'].float() - torch.log(tn.clamp(min=1e-4))).abs().cpu().numpy()
                        r['h_grav'] = angle_deg(out['gravity'], b['gravity']).cpu().numpy()
                        psig = torch.exp(out['pose_logsig'].float())
                        r['h_sig_rot'] = (psig[:, 0] * 57.3).cpu().numpy()
                        r['h_sig_dir'] = psig[:, 1].cpu().numpy()
                        r['h_chord_dir'] = (F.normalize(out['pose_dir'].float(), dim=1) - td).norm(dim=1).cpu().numpy()
                        r['h_sig_sp'] = psig[:, 2].cpu().numpy()
                        fe = (out['flow'].float() - b['flow']).norm(dim=1)
                        fv = (b['status'] == 0) & b['avail']['flow'].view(B, 1, 1)
                        fs = torch.exp(out['flow_logsig'].float()[:, 0]) * 2
                        r['h_flow'] = torch.where(fv, fe, torch.nan).nanmean((1, 2)).cpu().numpy()
                        r['h_flow_exp'] = torch.where(fv, fs, torch.nan).nanmean((1, 2)).cpu().numpy()
                        lfe, lfs = torch.log(fe + 1e-3), torch.log(fs)
                        r['h_flow_lc'] = _masked_corr(lfe, lfs, fv).cpu().numpy()
                        dl_full = out['depth_log'].float()[:, 0]
                        dv_full = (b['depth'][:, 0] > 0) & (b['avail']['metric'] & b['avail']['depth']).view(B, 1, 1)
                        de = (dl_full - torch.log(b['depth'][:, 0].clamp(min=1e-3))).abs()
                        dsg = torch.exp(out['depth_logsig'].float()[:, 0])
                        r['h_dep_err_cal'] = torch.where(dv_full, de, torch.nan).nanmean((1, 2)).cpu().numpy()
                        r['h_dep_sig_cal'] = torch.where(dv_full, dsg, torch.nan).nanmean((1, 2)).cpu().numpy()
                        r['h_dep_lc'] = _masked_corr(torch.log(de + 1e-4), torch.log(dsg), dv_full).cpu().numpy()
                    rec.setdefault((e.name, cond), []).append(r)
        print(f'[test] {tag} done', flush=True)
    return {k: {kk: np.concatenate([x[kk] for x in v]) for kk in v[0]} for k, v in rec.items()}


def _masked_corr(a, b, m):
    a = torch.where(m, a, torch.nan); b = torch.where(m, b, torch.nan)
    am = a - a.nanmean((1, 2), keepdim=True); bm = b - b.nanmean((1, 2), keepdim=True)
    num = (am * bm).nanmean((1, 2)); den = torch.sqrt((am ** 2).nanmean((1, 2)) * (bm ** 2).nanmean((1, 2))).clamp(min=1e-9)
    return num / den


# ----------------------------------------------------------------------------------------------------------- summary
def summarise(R):
    """-> dict[(enc, cond)][set][metric] = value (medians etc.)"""
    S = {}
    for (en, cond), r in R.items():
        sets = sorted(set(r['set'].tolist()))
        groups = {s: r['set'] == s for s in sets}
        groups['val'] = np.char.startswith(r['set'].astype(str), 'val/')
        groups['ho'] = np.char.startswith(r['set'].astype(str), 'ho/')
        out = {}
        for gname, gm in groups.items():
            o = {}
            med = lambda k, m: float(np.nanmedian(r[k][gm & m])) if (gm & m).sum() >= 5 else float('nan')
            for p in ('r', 'm', 'x', 'y', 'c', 'h'):
                if f'{p}_rot' not in r:
                    continue
                o[f'{p}_rot'] = med(f'{p}_rot', r['mpose'])
                o[f'{p}_dir'] = med(f'{p}_dir', r['mdir'])
                o[f'{p}_sp'] = med(f'{p}_sp', r['msp'])
                if f'{p}_grav' in r:
                    o[f'{p}_grav'] = med(f'{p}_grav', r['mgrav'])
            for p in ('r', 'm', 'c', 'h'):
                if f'{p}_dep_bias' in r:
                    b = r[f'{p}_dep_bias'][gm]
                    b = b[np.isfinite(b)]
                    if len(b) >= 5:
                        o[f'{p}_dep_absbias'] = float(np.mean(np.abs(b)))
                        o[f'{p}_dep_si'] = float(np.nanmean(r[f'{p}_dep_si'][gm]))
                        o[f'{p}_dep_absrel'] = float(np.nanmean(r[f'{p}_dep_absrel'][gm]))
            mm = r['match'][gm]
            if np.isfinite(mm).sum() >= 5:
                o['match'] = float(np.nanmean(mm)); o['match_zero'] = float(np.nanmean(r['match_zero'][gm]))
            # calibration (err / expected, log-corr) of MLP-probe sigmas and head sigmas
            def cal(ek, sk, m):
                e, s = r[ek][gm & m], r[sk][gm & m]
                ok = np.isfinite(e) & np.isfinite(s) & (e > 0) & (s > 0)
                if ok.sum() < 10:
                    return None
                return [float(e[ok].mean() / s[ok].mean()), float(np.corrcoef(np.log(e[ok]), np.log(s[ok]))[0, 1])]
            allm = np.ones(len(r['set']), bool)
            for nm, ek, sk, m in (('m_rot', 'm_rot', 'm_sig_rot', r['mpose']), ('m_dir', 'm_dir', 'm_sig_dir', r['mdir']),
                                  ('m_sp', 'm_sp', 'm_sig_sp', r['msp']),
                                  ('y_rot', 'y_rot', 'y_sig_rot', r['mpose']), ('y_dir', 'y_dir', 'y_sig_dir', r['mdir']),
                                  ('y_sp', 'y_sp', 'y_sig_sp', r['msp']), ('m_grav', 'm_grav', 'm_sig_grav', r['mgrav']),
                                  ('m_dep', 'm_dep_err_cal', 'm_dep_sig_cal', allm),
                                  ('h_rot', 'h_rot', 'h_sig_rot', r['mpose']), ('h_dir', 'h_chord_dir', 'h_sig_dir', r['mdir']),
                                  ('h_sp', 'h_sp', 'h_sig_sp', r['msp']), ('h_flow', 'h_flow', 'h_flow_exp', allm),
                                  ('h_dep', 'h_dep_err_cal', 'h_dep_sig_cal', allm)):
                if ek in r and sk in r:
                    c = cal(ek, sk, m)
                    if c:
                        o[f'cal_{nm}'] = c
            for k in ('h_flow_lc', 'h_dep_lc'):
                if k in r:
                    o[k + '_px'] = float(np.nanmean(r[k][gm]))
            if 'h_flow' in r:
                o['h_flow'] = float(np.nanmean(r['h_flow'][gm]))
            o['n'] = int(gm.sum())
            out[gname] = o
        S[f'{en}|{cond}'] = out
    return S


# ----------------------------------------------------------------------------------------------------------- feeds
def feed_root(name):
    m = json.load(open(f'{ENC}/ckpt/teacher-s-v3b/side_final/{name}/meta.json'))
    return m['feed_root']


def load_side(p):
    with open(p, 'rb') as f:
        hd = np.fromfile(f, np.int32, 5)
        return np.fromfile(f, np.float16).reshape(hd[1], hd[2], hd[3], hd[4]).astype(np.float32)


def quat_R(q):
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z); R[:, 0, 1] = 2 * (x * y - z * w); R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w); R[:, 1, 1] = 1 - 2 * (x * x + z * z); R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w); R[:, 2, 1] = 2 * (y * z + x * w); R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def cov_stats(P, G, C, gross=2.5):
    """structured depth covariance at side_gt cells for one flight. P [n,30,40] ln depth, G ln GT (NaN = none),
    C [n,3+k,30,40] = ln sig_rel, ln sig_abs (per-pixel-only ablation), ln sig_scale, basis k.  Per frame: e = P - G (cells with
    a value, |e| < gross); relative part r = e - median_frame(e). Returns calibration and per-point NLL (structured Gaussian vs
    per-pixel Gaussian ablation vs the v3b-style Laplace head sigma is reported separately)."""
    sys.path.insert(0, ENC + '/temporal')
    from tmodel import structured_nll
    n = len(P)
    E = P - G
    M = np.isfinite(E) & (np.abs(np.nan_to_num(E, nan=9)) < gross)
    cnt = M.reshape(n, -1).sum(1)
    ok = cnt >= 20
    if ok.sum() < 10:
        return None
    idx = np.nonzero(ok)[0]
    Ef, Mf = E[idx].reshape(len(idx), -1), M[idx].reshape(len(idx), -1)
    Cf = C[idx].reshape(len(idx), C.shape[1], -1)
    lr, la, ls, Bm = Cf[:, 0], Cf[:, 1], Cf[:, 2, 0], Cf[:, 3:].transpose(0, 2, 1)
    med = np.array([np.median(e[m]) for e, m in zip(Ef, Mf)])
    R = Ef - med[:, None]
    zr = (R / np.exp(lr))[Mf]
    sig_tot = np.sqrt(np.exp(2 * lr) + np.exp(2 * ls)[:, None] + (Bm ** 2).sum(2))
    ea = np.abs(Ef)[Mf]
    st = sig_tot[Mf]
    sa = np.exp(la)[Mf]
    zs = med / np.exp(ls)
    t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).float()
    r_ = t(np.where(Mf, Ef, 0)); v_ = torch.from_numpy(Mf)
    nll_s, maha, _ = structured_nll(r_, v_, t(lr), t(ls), t(Bm))
    nll_d, maha_d, _ = structured_nll(r_, v_, t(la), None, None)
    nll_r, _, _ = structured_nll(r_, v_, t(lr), None, None)          # relative sigma only (no scale/basis): must be bad
    flb = float(np.median(Ef[Mf]))
    return {'rel_zrms': float(np.sqrt(np.mean(zr ** 2))), 'rel_cov1': float(np.mean(np.abs(zr) < 1)), 'rel_cov2': float(np.mean(np.abs(zr) < 2)),
            'rel_err_sig_logcorr': float(np.corrcoef(np.log(np.abs(R[Mf]) + 1e-4), lr[Mf])[0, 1]),
            'scale_zrms': float(np.sqrt(np.mean(zs ** 2))), 'scale_sig': float(np.exp(ls).mean()), 'scale_err_rms': float(np.sqrt(np.mean(med ** 2))),
            'scale_cov1': float(np.mean(np.abs(zs) < 1)), 'flight_bias': flb, 'flight_bias_z': flb / float(np.exp(ls).mean()),
            'abs_cov1': float(np.mean(ea < st)), 'abs_cov2': float(np.mean(ea < 2 * st)),
            'abs_cov1_diag': float(np.mean(ea < sa)), 'abs_cov2_diag': float(np.mean(ea < 2 * sa)),
            'nll_struct': float(nll_s.mean()), 'nll_diag': float(nll_d.mean()), 'nll_relonly': float(nll_r.mean()),
            'maha_struct': float(maha.mean()), 'maha_diag': float(maha_d.mean()),
            'basis_rms': float(np.sqrt((Bm ** 2).sum(2).mean())), 'sig_rel_med': float(np.median(np.exp(lr[Mf])))}


def flight_stats(P, G, S=None):
    """side_stats + side_drift statistics for one flight. P, G [n,30,40] ln depth (G NaN = no value)"""
    m = np.isfinite(G) & np.isfinite(P)
    if m.sum() < 50:
        return None
    e = P[m] - G[m]
    b = float(np.median(e))
    o = {'bias': b, 'spread': 1.4826 * float(np.median(np.abs(e - b))), 'absrel': float(np.mean(np.abs(np.expm1(e))))}
    if S is not None:          # per-point calibration of ln-depth sigma (Laplace: E|e| = sigma), raw and after removing the flight bias
        s = np.exp(S[m])
        ae, ab = np.abs(e), np.abs(e - b)
        o['cal_ratio'] = float(ae.mean() / s.mean()); o['cal_ratio_debiased'] = float(ab.mean() / s.mean())
        o['cal_logcorr'] = float(np.corrcoef(np.log(ae + 1e-4), np.log(s))[0, 1])
        o['cal_logcorr_debiased'] = float(np.corrcoef(np.log(ab + 1e-4), np.log(s))[0, 1])
        o['cov_1sig'] = float((ae < s).mean()); o['cov_2sig'] = float((ae < 2 * s).mean())   # Laplace ideal .632 / .865 (raw, incl. scale)
    n = len(G)
    # relative depth: error after removing each frame's median error (within-frame ln-depth differences), and its 1 s consistency
    # (same cell, frames k and k+20, change of the frame-demeaned error)
    ef_ = np.where(m, P - G, np.nan)
    c_ = m.reshape(n, -1).sum(1)
    ok_ = c_ >= 20
    if ok_.sum() >= 10:
        fm = np.full(n, np.nan); fm[ok_] = np.nanmedian(ef_[ok_].reshape(ok_.sum(), -1), 1)
        r_ = ef_ - fm[:, None, None]
        rv = r_[ok_][np.isfinite(r_[ok_])]
        o['rel_sd'] = 1.4826 * float(np.median(np.abs(rv)))
        o['rel_mae'] = float(np.mean(np.abs(rv)))
        if S is not None:
            sv_ = np.exp(np.where(m, S, np.nan))[ok_]
            fin = np.isfinite(r_[ok_]) & np.isfinite(sv_)
            o['cal_ratio_rel'] = float(np.abs(r_[ok_][fin]).mean() / sv_[fin].mean())
        if n > 20:
            dd = (r_[20:] - r_[:-20])[ok_[20:] & ok_[:-20]]
            dd = dd[np.isfinite(dd)]
            if dd.size > 50:
                o['rel_d1s'] = 1.4826 * float(np.median(np.abs(dd)))
    ef = np.where(m, P - G, np.nan)
    cnt = m.reshape(n, -1).sum(1)
    ok = cnt >= 20
    if ok.sum() >= 40:
        bk = np.full(n, np.nan); bk[ok] = np.nanmedian(ef[ok].reshape(ok.sum(), -1), 1)
        bc = bk - np.nanmedian(bk)
        idx = np.nonzero(ok)[0]
        ma = np.array([np.nanmean(bc[max(0, i - 10):i + 10]) for i in idx])
        d1 = [abs(bk[i] - bk[i - 20]) for i in idx if i >= 20 and ok[i - 20]]
        o.update({'frame_sd': float(np.nanstd(bc)), 'avg1s_sd': float(np.std(ma)), 'd1s': float(np.mean(d1)) if d1 else float('nan')})
    return o


@torch.no_grad()
def feed_gt_motion(feed, n):
    """camera-frame GT velocity (central difference) and IMU gravity direction per frame"""
    sys.path.insert(0, ENC + '/temporal')
    import tdata
    f = tdata.Flight(feed, 'x')
    n = min(n, f.n)
    v = np.zeros((n, 3))
    for k in range(n):
        a, b = max(0, k - 1), min(n - 1, k + 1)
        v[k] = f.R[k].T @ (f.p[b] - f.p[a]) / max(f.t[b] - f.t[a], 1e-3)
    return v, f.grav[:n], f.t[:n]


def run_feeds(encs, probes, max_frames, sets=FEED_SETS, max_flights=0):
    res = {}
    for s in sets:
        root = feed_root(s)
        gtd = os.path.join(SIDE_GT, s)
        fls = [f for f in sorted(os.listdir(gtd)) if f.endswith('.bin')]
        for fl in (fls[:max_flights] if max_flights else fls):
            if not fl.endswith('.bin'):
                continue
            name = fl[:-4]
            feed = os.path.join(root, name)
            if not os.path.isdir(feed):
                continue
            cj = json.load(open(os.path.join(feed, 'config.json')))
            n = int(open(os.path.join(feed, 'shape.txt')).read().split()[0])
            nn_ = min(n, max_frames)
            fr = np.memmap(os.path.join(feed, 'frames.g8'), dtype=np.uint8, mode='r')[:nn_ * H * W].reshape(nn_, H, W)
            G = load_side(os.path.join(gtd, fl))[:nn_, :, :, 0]
            gt = np.fromfile(os.path.join(feed, 'gt.f64')).reshape(n, 7)[:nn_]
            K = torch.tensor([[cj['fx'], cj['fy'], cj['cx'], cj['cy']]], device=DEV, dtype=torch.float32)
            ex = cell_extras(K, 1)
            # GT motion per frame for jitter: translation (m) and rotation (deg) between k and k+1, k and k+4
            Rg = quat_R(gt[:, 3:7]); pg = gt[:, :3]
            def rel(a, b_):
                dp = np.linalg.norm(pg[b_] - pg[a], axis=1)
                Rr = np.einsum('nji,njk->nik', Rg[a], Rg[b_])
                ang = np.degrees(np.arccos(np.clip((np.trace(Rr, axis1=1, axis2=2) - 1) / 2, -1, 1)))
                return dp, ang
            a1 = np.arange(nn_ - 1); dp1, an1 = rel(a1, a1 + 1)
            a4 = np.arange(nn_ - 4); dp4, an4 = rel(a4, a4 + 4)
            static = (dp1 < 5e-4) & (an1 < 0.03)
            moving4 = (dp4 > 0.03)
            for e in encs:
                P = probes[e.name]
                def fn(d, g, hd, P=P):
                    r_, m_, ms_ = probe_depth_map(P, d, ex.expand(d.shape[0], -1, -1, -1))
                    return r_.cpu(), m_.cpu(), (hd.cpu() if hd is not None else None), g.cpu(), ms_.cpu()
                outs = e.sequence(fr, K, fn, feed=feed)
                preds = {'r_dep': torch.cat([o[0] for o in outs]).numpy(), 'm_dep': torch.cat([o[1] for o in outs]).numpy()}
                sig = {'m_dep': torch.cat([o[4] for o in outs]).numpy()}
                if outs[0][2] is not None:
                    hh_ = torch.cat([o[2] for o in outs]).numpy()
                    preds['h_dep'], sig['h_dep'] = hh_[:, 0], hh_[:, 1]
                    if hh_.shape[1] > 2:
                        cs = cov_stats(hh_[:, 0], G, hh_[:, 2:])
                        if cs:
                            res.setdefault(e.name, {}).setdefault(s, {}).setdefault('cov', []).append(cs)
                gg = torch.cat([o[3] for o in outs])
                ent = res.setdefault(e.name, {}).setdefault(s, {})
                if e.heads:            # motion read-out on the flight vs GT velocity (central difference) and IMU gravity
                    mo = e.feed_motion(fr, K, feed)
                    v, gr, tt = feed_gt_motion(feed, nn_)
                    sp = np.linalg.norm(v, axis=1)
                    vd = v / np.maximum(sp, 1e-6)[:, None]
                    mm = ent.setdefault('motion', {'vdir': [], 'sp': [], 'grav': [], 'sig_vdir': [], 'chord': [], 'sig_sp': []})
                    ok = sp > 0.3
                    pdv = mo['vdir'] / np.linalg.norm(mo['vdir'], axis=1, keepdims=True)
                    mm['vdir'] += np.degrees(np.arccos(np.clip((pdv * vd).sum(1), -1, 1)))[ok].tolist()
                    mm['chord'] += np.linalg.norm(pdv - vd, axis=1)[ok].tolist()
                    ok2 = sp > 0.1
                    mm['sp'] += np.abs(mo['lnspeed'] - np.log(np.maximum(sp, 1e-3)))[ok2].tolist()
                    pg_ = mo['grav'] / np.linalg.norm(mo['grav'], axis=1, keepdims=True)
                    mm['grav'] += np.degrees(np.arccos(np.clip((pg_ * gr).sum(1), -1, 1))).tolist()
                    if 'ls_vdir' in mo:
                        mm['sig_vdir'] += np.exp(mo['ls_vdir'])[ok].tolist(); mm['sig_sp'] += np.exp(mo['ls_sp'])[ok2].tolist()
                for k, pd in preds.items():
                    st = flight_stats(pd, G, sig.get(k))
                    if st:
                        ent.setdefault(k, []).append(st)
                # jitter of the standardised global embedding; static vs moving
                gs = P['sg'](gg.to(DEV)).cpu().numpy()
                dg1 = np.linalg.norm(gs[1:] - gs[:-1], axis=1) / math.sqrt(gs.shape[1])
                dg4 = np.linalg.norm(gs[4:] - gs[:-4], axis=1) / math.sqrt(gs.shape[1])
                med1 = np.array([np.median(x) for x in preds['m_dep']])
                dd1 = np.abs(np.diff(med1)) / math.sqrt(2)
                j = ent.setdefault('jitter', {'g_static': [], 'g_move4': [], 'g_all1': [], 'd_static': [], 'd_all1': []})
                j['g_static'] += dg1[static].tolist(); j['g_move4'] += dg4[moving4].tolist(); j['g_all1'] += dg1.tolist()
                j['d_static'] += dd1[static].tolist(); j['d_all1'] += dd1.tolist()
            print(f'[feeds] {s}/{name} {nn_} frames, static pairs {int(static.sum())}', flush=True)
    # aggregate
    agg = {}
    for en, sets_ in res.items():
        for s, ent in sets_.items():
            o = {}
            for k, lst in ent.items():
                if k == 'motion':
                    mm = lst
                    q = {'vdir_med': float(np.median(mm['vdir'])) if mm['vdir'] else float('nan'),
                         'sp_med': float(np.median(mm['sp'])) if mm['sp'] else float('nan'),
                         'grav_med': float(np.median(mm['grav'])) if mm['grav'] else float('nan'), 'n': len(mm['vdir'])}
                    if mm['sig_vdir']:
                        c, sv = np.array(mm['chord']), np.array(mm['sig_vdir'])
                        e_, ss = np.array(mm['sp']), np.array(mm['sig_sp'])
                        q.update({'cal_vdir': [float(c.mean() / sv.mean()), float(np.corrcoef(np.log(c + 1e-4), np.log(sv))[0, 1])],
                                  'cal_sp': [float(e_.mean() / ss.mean()), float(np.corrcoef(np.log(e_ + 1e-4), np.log(ss))[0, 1])]})
                    o['motion'] = q
                    continue
                if k == 'cov':
                    o['cov'] = {kk: float(np.nanmean([x[kk] for x in lst])) for kk in lst[0]}
                    o['cov']['flights'] = len(lst)
                    o['cov']['flight_bias_zrms'] = float(np.sqrt(np.mean([x['flight_bias_z'] ** 2 for x in lst])))
                    continue
                if k == 'jitter':
                    j = lst
                    md_ = lambda v: float(np.median(v)) if len(v) else float('nan')
                    o['jitter'] = {'n_static': len(j['g_static']), 'g_static': md_(j['g_static']), 'g_move4': md_(j['g_move4']),
                                   'g_all1': md_(j['g_all1']), 'ratio_static_move4': md_(j['g_static']) / max(md_(j['g_move4']), 1e-9),
                                   'd_static_sd': float(np.sqrt(np.mean(np.square(j['d_static'])))) if j['d_static'] else float('nan'),
                                   'd_all1_sd': float(np.sqrt(np.mean(np.square(j['d_all1']))))}
                    continue
                B = np.array([x['bias'] for x in lst])
                gv = lambda key: float(np.nanmean([x.get(key, np.nan) for x in lst]))
                o[k] = {'flights': len(lst), 'bias_mean': float(B.mean()), 'bias_sd': float(B.std()), 'abs_bias': float(np.abs(B).mean()),
                        'spread': gv('spread'), 'absrel': gv('absrel'), 'frame_sd': gv('frame_sd'), 'avg1s_sd': gv('avg1s_sd'), 'd1s': gv('d1s'),
                        'cal_ratio': gv('cal_ratio'), 'cal_ratio_debiased': gv('cal_ratio_debiased'), 'cal_logcorr': gv('cal_logcorr'),
                        'cal_logcorr_debiased': gv('cal_logcorr_debiased'), 'cov_1sig': gv('cov_1sig'), 'cov_2sig': gv('cov_2sig'),
                        'rel_sd': gv('rel_sd'), 'rel_mae': gv('rel_mae'), 'rel_d1s': gv('rel_d1s'), 'cal_ratio_rel': gv('cal_ratio_rel')}
            agg.setdefault(en, {})[s] = o
    return agg


# ----------------------------------------------------------------------------------------------------------- collapse
@torch.no_grad()
def collapse(bank):
    out = {}
    for name, bk in bank.items():
        for k, x in (('global', bk['g1'][:4096].float()), ('cell', bk['cf'][:8192, :-3].float())):
            x = x - x.mean(0)
            s = torch.linalg.svdvals(x.to(DEV)).cpu()
            p = s ** 2 / (s ** 2).sum()
            er = float(torch.exp(-(p * torch.log(p.clamp(min=1e-12))).sum()))
            std = x.std(0)
            out[f'{name}/{k}'] = {'dims': x.shape[1], 'erank': er, 'erank_frac': er / x.shape[1],
                                  'dead_frac': float((std < 1e-3 * std.max()).float().mean()), 'std_cv': float(std.std() / std.mean())}
    return out


# ----------------------------------------------------------------------------------------------------------- main
def build_encs(ckpt, extra_random=True):
    if 'teacher-t' in ckpt:            # temporal teacher checkpoint (temporal/ttrain.py): EMA weights
        sys.path.insert(0, ENC + '/temporal')
        from tmodel import TemporalTeacher
        ck = torch.load(ckpt, map_location='cpu', weights_only=True)
        base, cfg, _ = load_model(ck['args']['init'])
        tm = TemporalTeacher(base)
        if ck['args'].get('cov_k'):
            tm.add_cov(ck['args']['cov_k'])
        tm = tm.to(DEV)
        tm.load_state_dict(ck['ema'])
        encs = [TEnc(tm.eval(), cfg, 'model')]
        if extra_random:
            torch.manual_seed(0)
            encs.append(Enc(build_model(cfg).to(DEV).eval(), cfg, 'random', False))
        return encs, cfg, ck
    model, cfg, ck = load_model(ckpt)
    model.eval()
    encs = [Enc(model, cfg, 'model', True)]
    if extra_random:
        torch.manual_seed(0)
        rm = build_model(cfg).to(DEV).eval()
        encs.append(Enc(rm, cfg, 'random', False))
    return encs, cfg, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-lab', type=int, default=9600)
    ap.add_argument('--n-real', type=int, default=2400)
    ap.add_argument('--n-val', type=int, default=2400)
    ap.add_argument('--n-ho', type=int, default=1600)
    ap.add_argument('--n-realval', type=int, default=1200)
    ap.add_argument('--feed-frames', type=int, default=1200)
    ap.add_argument('--skip-feeds', action='store_true')
    ap.add_argument('--feed-sets', nargs='+', default=FEED_SETS)
    ap.add_argument('--max-flights', type=int, default=0)
    ap.add_argument('--feeds-only', action='store_true', help='load probes from OUT/probes.pt, run feeds, merge into embed_eval.json')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    encs, cfg, ck = build_encs(a.ckpt)
    print(f'[eval] {a.ckpt} step {ck.get("step")}', flush=True)
    if a.feeds_only:
        probes = unpack_probes(torch.load(os.path.join(a.out, 'probes.pt'), weights_only=True))
        res = json.load(open(os.path.join(a.out, 'embed_eval.json')))
        res['feeds'] = run_feeds(encs, probes, a.feed_frames, a.feed_sets, a.max_flights)
        json.dump(res, open(os.path.join(a.out, 'embed_eval.json'), 'w'), indent=1)
        print(f'[eval] feeds done {time.time() - t0:.0f} s', flush=True)
        return
    bank, lab = collect_train(encs, cfg, a.n_lab, a.n_real)
    coll = collapse(bank)
    probes = fit_probes(bank, lab)
    del bank
    torch.save(pack_probes(probes), os.path.join(a.out, 'probes.pt'))
    print(f'[eval] probes fitted {time.time() - t0:.0f} s', flush=True)
    R = run_tests(encs, probes, cfg, test_sets(cfg, a.n_val, a.n_ho, a.n_realval), ref=encs[0])
    S = summarise(R)
    res = {'ckpt': a.ckpt, 'step': ck.get('step'), 'probes': S, 'collapse': coll}
    json.dump(res, open(os.path.join(a.out, 'embed_eval.json'), 'w'), indent=1)
    print(f'[eval] tests done {time.time() - t0:.0f} s', flush=True)
    if not a.skip_feeds:
        res['feeds'] = run_feeds(encs, probes, a.feed_frames, a.feed_sets, a.max_flights)
        json.dump(res, open(os.path.join(a.out, 'embed_eval.json'), 'w'), indent=1)
    print(f'[eval] all done {time.time() - t0:.0f} s -> {a.out}/embed_eval.json', flush=True)


if __name__ == '__main__':
    main()
