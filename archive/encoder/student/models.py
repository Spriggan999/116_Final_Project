"""student/models.py: wasm-sized student pair networks for the shared trainer (enc/train.py). Owner: encstudent.

A student is a WHOLE model (not an encoder for the teacher's decoder): an early-fusion pair network from ladder.make_spec().
    out = model(img1, img2, K)        img1 = older frame (labels live on it, as for the teacher), img2 = newer frame
It returns the same out-dict keys as lib.model.MultiTaskModel, so losses / metrics / panels / distillation work unchanged.

Arithmetic (identical to quant/netgen.py and kernel/enc_kernel.h once QAT is on):
    image    integer 2x2 block sums 0..1020 (green / RGB / learned colour mix)
    trunk    activations u = a / 127 with a in 0..127 (ReLU clipped at 1.0), conv + batch-norm in the float phase;
             after `qat_start` training forwards the batch-norm is frozen (affine), weights and activations are rounded
             exactly like the integer kernel (power-of-two shift per layer), gradients pass straight through.
    head     8 linear int16 channels in Q8 on the output grid (20x15 or 40x30):
             0 metric log depth - logf - 1   1 depth log sigma + 1.5   2,3 flow / FLOW_SCALE (full-res px, img1 -> img2)
             4 flow log sigma   5 validity logit   6 relative log depth   7 keypoint logit
Training-only float heads (never in the wasm): normals, semantics, sky, instances, 4 non-valid status logits, pixel /
image embeddings, pose, gravity.  The pose/gravity tail reads a 3x4 average pool of the deepest byte feature.

export_weights(model) -> integer weights for netgen.generate();  model.int_mode = True runs the trunk with exactly those
integers in float64 (the numbers reported for a student come from this path).
"""
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE / 'quant')):
    if p not in sys.path:
        sys.path.insert(0, p)
import ladder  # noqa: E402

FLOW_SCALE = 4.0      # head units -> full-resolution pixels
HEAD_Q = 256.0        # head fixed point (Q8)
MIX_SHIFT = 11
BN_EPS = 1e-5


def ste(x, xq):
    return x + (xq - x).detach()


class QLayer(nn.Module):
    """stem / dw / pw (conv + BN + clip to [0,1]) or head (linear, Q8 int16)."""

    def __init__(self, l):
        super().__init__()
        op = l['op']
        self.name, self.op = l['name'], op
        self.kind = 'head' if l.get('o16') else op
        self.stride = l.get('s', 1)
        cin, cout = l['cin'], l['cout']
        k = l['k'] if op == 'stem' else (3 if op in ('dw', 'conv3') else 1)
        self.pad = l.get('pad', 0) if op == 'stem' else (1 if k == 3 else 0)
        self.groups = cout if op == 'dw' else 1
        self.weight = nn.Parameter(torch.empty(cout, cin // self.groups, k, k))
        if self.kind == 'head':
            nn.init.normal_(self.weight, std=0.02)
            self.bias = nn.Parameter(torch.zeros(cout))
        else:
            nn.init.kaiming_normal_(self.weight, nonlinearity='relu')
            self.gamma = nn.Parameter(torch.full((cout,), 0.35))
            self.beta = nn.Parameter(torch.full((cout,), 0.25))
            self.register_buffer('rm', torch.zeros(cout))
            self.register_buffer('rv', torch.ones(cout))
        # integer mapping: wi = round(w * A * 2^s), bi = round(b * Bq * 2^s)
        self.A = {'stem': 127.0 / 1020.0, 'head': HEAD_Q / 127.0}.get(self.kind, 1.0)
        self.Bq = HEAD_Q if self.kind == 'head' else 127.0
        self.lo, self.hi = (-32768.0, 32767.0) if self.kind == 'head' else (0.0, 127.0)
        self.wmax = 32767.0 if self.kind == 'stem' else 127.0

    def affine(self):
        if self.kind == 'head':
            return self.weight, self.bias
        g = self.gamma / torch.sqrt(self.rv + BN_EPS)
        return self.weight * g.view(-1, 1, 1, 1), self.beta - self.rm * g

    @torch.no_grad()
    def quantise(self, w, b):
        """-> integer-valued float64 tensors wi, bi and the shift (the integer contract of quant/netgen.py)."""
        w, b = w.detach().double() * self.A, b.detach().double() * self.Bq
        m = float(w.abs().max().clamp(min=1e-12))
        s = int(math.floor(math.log2(self.wmax / m)))
        l1 = w.abs().flatten(1).sum(1)
        if self.kind == 'stem':
            lim = float((2.0 ** 31 - 2) / (l1 * 1020 + b.abs() + 0.5 + 1020 * w[0].numel() * 2.0 ** -10).max())
            s = min(s, int(math.floor(math.log2(lim))), 15)
        elif self.kind == 'dw':
            lim = float(32767.0 / (127 * l1 + b.abs() + 0.5).max())
            s = min(s, int(math.floor(math.log2(max(lim, 1e-9)))), 7)
        else:
            s = min(s, 14)
        s = max(s, 1)
        while True:
            wi = torch.round(w * 2.0 ** s).clamp(-self.wmax, self.wmax)
            bi = torch.round(b * 2.0 ** s)
            if self.kind != 'dw':
                break
            r = 2.0 ** (s - 1)
            room = 32767.0 - 127 * wi.abs().flatten(1).sum(1)
            if bool(((bi + r).abs() <= room).all()) or s == 1:
                room = room.clamp(min=0)
                bi = torch.minimum(torch.maximum(bi, -room - r), room - r)
                break
            s -= 1
        return wi, bi, s

    def conv(self, x, w, b=None):
        return F.conv2d(x, w, b, self.stride, self.pad, 1, self.groups)

    def forward(self, u, qat):
        """u: real-valued input (image / 1020 for the stem, a / 127 otherwise)"""
        if not qat:
            if self.kind == 'head':
                return self.conv(u, self.weight, self.bias)
            y = self.conv(u, self.weight)
            y = F.batch_norm(y, self.rm, self.rv, self.gamma, self.beta, self.training, 0.05, BN_EPS)
            return y.clamp(0, 1)
        w, b = self.affine()
        wi, bi, s = self.quantise(w, b)
        wq = (wi / (self.A * 2.0 ** s)).to(w.dtype)
        bq = (bi / (self.Bq * 2.0 ** s)).to(w.dtype)
        y = self.conv(u, ste(w, wq), ste(b, bq))
        cont = y.clamp(self.lo / self.Bq, self.hi / self.Bq)
        q = torch.floor(y * self.Bq + 0.5).clamp(self.lo, self.hi) / self.Bq
        return ste(cont, q)

    @torch.no_grad()
    def forward_int(self, a, wi, bi, s):
        """exact integers in float64: a = integer input (block sums or bytes) -> integer output"""
        acc = self.conv(a, wi, bi)
        return torch.floor((acc + 2.0 ** (s - 1)) / 2.0 ** s).clamp(self.lo, self.hi)


class StudentPairNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        m = cfg.model
        self.spec = ladder.make_spec(m.get('student', 'S1'), m.get('chans', 'g'), **dict(m.get('spec_args') or {}))
        sp = self.spec
        self.chans, self.step = sp['chans'], sp['step']
        self.f_canon = float(m.get('f_canon', 100.0))
        self.qat_start = int(m.get('qat_start', 0))
        self.n_sem, self.n_status = int(cfg.data.n_sem), int(cfg.data.n_status)
        self.layers = nn.ModuleDict({l['name']: QLayer(l) for l in sp['layers'] if l['op'] in ('stem', 'dw', 'pw', 'conv3')})
        self.register_buffer('nfwd', torch.zeros((), dtype=torch.long))
        self.int_mode = bool(int(os.environ.get('STUDENT_INT', '0')))     # 1: run the exported integer network (reported numbers)
        if self.chans.startswith('mix'):
            init = [[0.25, 0.5, 0.25]] if sp['c0'] == 1 else [[0.2, 0.4, 0.2], [0.4, -0.2, -0.2]]
            self.mix_m = nn.Parameter(torch.tensor(init))
            self.mix_b = nn.Parameter(torch.tensor(0.0 if sp['c0'] == 1 else 200.0))
        head = sp['layers'][-1]
        assert head['name'] == 'head' and head['cout'] == ladder.HEAD_C
        self.feat_name = head['src']
        by = {l['name']: l for l in sp['layers']}
        self.gh, self.gw = head['h'], head['w']
        C = by[self.feat_name]['cout']
        deep = min((l for l in sp['layers'] if l['typ'] == 'u7'), key=lambda l: (l['h'] * l['w'], -sp['layers'].index(l)))
        self.deep_name, Cd = deep['name'], deep['cout']
        # training-only float heads
        hd = int(m.get('aux_dim', 64))
        self.n_aux = 3 + self.n_sem + 1 + 1 + 2 + (self.n_status - 1)
        self.aux = nn.Sequential(nn.Conv2d(C, hd, 1), nn.ReLU(inplace=True), nn.Conv2d(hd, self.n_aux, 1))
        e_px, e_img = int(m.get('emb_px', 128)), int(m.get('emb_img', 128))
        self.emb_px = nn.Sequential(nn.Conv2d(C, e_px, 1), nn.ReLU(inplace=True), nn.Conv2d(e_px, e_px, 1))
        pd = int(m.get('pose_dim', 48))
        self.glob = nn.Sequential(nn.Linear(12 * Cd + 1, pd), nn.ReLU(inplace=True), nn.Linear(pd, 13))
        self.emb_img = nn.Sequential(nn.Linear(Cd, e_img), nn.ReLU(inplace=True), nn.Linear(e_img, e_img))
        # trainer / eval compatibility: 4 pyramid levels (strides 4, 8, 16, 32 of the 320x240 frame)
        self.channels = [C, C, Cd, Cd]
        self.encoder = self.layers

    # ------------------------------------------------------------------ input
    def image(self, img, quant=True):
        """img [B,3,H,W] in 0..1 -> block sums [B,c0,hi,wi] (0..1020)"""
        x = torch.round(img.float() * 255.0)
        if self.step == 2:
            s = x[:, :, 0::2, 0::2] + x[:, :, 0::2, 1::2] + x[:, :, 1::2, 0::2] + x[:, :, 1::2, 1::2]
        else:
            s = x[:, :, 1::4, 1::4] + x[:, :, 1::4, 2::4] + x[:, :, 2::4, 1::4] + x[:, :, 2::4, 2::4]
        if self.chans == 'g':
            return s[:, 1:2]
        if self.chans == 'rgb':
            return s
        mi, bi = self.mix_int()
        acc = torch.einsum('bchw,nc->bnhw', s.double(), mi) + bi
        q = torch.floor((acc + 2.0 ** (MIX_SHIFT - 1)) / 2.0 ** MIX_SHIFT).clamp(0, 1020)
        cont = (torch.einsum('bchw,nc->bnhw', s, self.mix_m.float()) + self.mix_b.float()).clamp(0, 1020)
        return ste(cont, q.float())

    def mix_int(self):
        mi = torch.round(self.mix_m.detach().double() * 2.0 ** MIX_SHIFT).clamp(-32767, 32767)
        return mi, float(torch.round(self.mix_b.detach().double() * 2.0 ** MIX_SHIFT))

    # ------------------------------------------------------------------ trunk
    def qat_on(self):
        return self.qat_start >= 0 and int(self.nfwd) >= self.qat_start

    def trunk(self, x_new, x_old, qat):
        """block sums of the newer and older frame -> dict name -> real-valued tensor (bytes / 127, head in real units)"""
        T = {'img': torch.cat([x_new, x_old], 1) / 1020.0}
        for l in self.spec['layers']:
            op, x = l['op'], T[l['src']]
            if l['name'] in self.layers:
                y = self.layers[l['name']](x, qat)
            elif op == 'up2':
                y = x.repeat_interleave(2, 2).repeat_interleave(2, 3)
            elif op == 'add':
                y = (x + T[l['src2']]).clamp(max=1.0)
            else:
                raise KeyError(op)
            T[l['name']] = y
        return T

    @torch.no_grad()
    def trunk_int(self, x_new, x_old, W=None):
        """the exported integer network (float64 holds the integers exactly); same output convention as trunk()"""
        W = W or export_weights(self)
        T = {'img': torch.cat([x_new, x_old], 1).double()}
        for l in self.spec['layers']:
            op, x = l['op'], T[l['src']]
            if l['name'] in self.layers:
                p = W[l['name']]
                dev = x.device
                y = self.layers[l['name']].forward_int(x, torch.as_tensor(p['w'], dtype=torch.float64, device=dev),
                                                       torch.as_tensor(p['b'], dtype=torch.float64, device=dev), p['shift'])
            elif op == 'up2':
                y = x.repeat_interleave(2, 2).repeat_interleave(2, 3)
            elif op == 'add':
                y = (x + T[l['src2']]).clamp(max=127)
            T[l['name']] = y
        out = {}
        for l in self.spec['layers']:
            out[l['name']] = (T[l['name']] / (HEAD_Q if l['typ'] == 'i16' else 127.0)).float()
        out['_int'] = T
        return out

    # ------------------------------------------------------------------ model API
    def encode(self, img):
        """single images -> 4-level pyramid (static pair: the image is both frames); for linear probes"""
        with torch.autocast('cuda', enabled=False):
            x = self.image(img)
            T = self.trunk_int(x, x) if self.int_mode else self.trunk(x, x, self.qat_on())
            return self._pyramid(T)

    def _pyramid(self, T):
        f, d = T[self.feat_name], T[self.deep_name]
        return [f, f, d, d]

    def forward(self, img1, img2, K, **kw):
        B, _, H, Wd = img1.shape
        with torch.autocast('cuda', enabled=False):
            img1, img2, K = img1.float(), img2.float(), K.float()
            x1, x2 = self.image(img1), self.image(img2)
            if self.training:
                self.nfwd += 1
            # one batch of 2B: [pair as given (labels on img1), frames swapped (labels on img2; features of frame 2)]
            xn, xo = torch.cat([x2, x1], 0), torch.cat([x1, x2], 0)
            T = self.trunk_int(xn, xo) if self.int_mode else self.trunk(xn, xo, self.qat_on())
            y, f, d = T['head'], T[self.feat_name], T[self.deep_name]
            y1, f1 = y[:B], f[:B]
            up = lambda t: F.interpolate(t, size=(H, Wd), mode='bilinear', align_corners=False)
            logf = torch.log(K[:, 0] * (320.0 / Wd) / self.f_canon).view(B, 1, 1, 1)
            yu, au = up(y1), up(self.aux(f1))
            ns = self.n_sem
            lsm = F.log_softmax(au[:, 7 + ns:], 1)
            out = {
                'depth_log': yu[:, 0:1] + logf + 1.0,
                'depth_logsig': yu[:, 1:2].clamp(-6, 4) - 1.5,
                'flow': yu[:, 2:4] * FLOW_SCALE,
                'flow_logsig': yu[:, 4:5].clamp(-6, 6),
                'status': torch.cat([yu[:, 5:6], lsm], 1),          # P(valid) = sigmoid(head channel 5)
                'depth_rel': yu[:, 6:7],
                'kp': yu[:, 7:8],
                'normals': F.normalize(au[:, 0:3], dim=1, eps=1e-6),
                'sem': au[:, 3:3 + ns],
                'sky': au[:, 3 + ns:4 + ns],
                'inst_center': au[:, 4 + ns:5 + ns],
                'inst_offset': au[:, 5 + ns:7 + ns] * 16.0,
                'head_grid': y1,
            }
            out['flows'] = [out['flow']]
            out['depth_log_2'] = up(y[B:, 0:1]) + logf + 1.0      # frame-2 metric log depth (swapped pass; same K for both frames)
            g = torch.cat([F.adaptive_avg_pool2d(d, (3, 4)).flatten(1), logf.view(B, 1).repeat(2, 1)], 1)
            o = self.glob(g)
            o1 = o[:B]
            out.update({
                'pose_rot': o1[:, 0:3] * 0.05,
                'pose_dir': F.normalize(o1[:, 3:6] + torch.tensor([0., 0., 1e-3], device=o.device), dim=1, eps=1e-6),
                'pose_logscale': o1[:, 6] - 3.0,
                'pose_logsig': torch.stack([o1[:, 7] - 4.0, o1[:, 8] - 1.0, o1[:, 9]], 1).clamp(-9, 4),
                'gravity': F.normalize(o1[:, 10:13], dim=1, eps=1e-6),
            })
            px = F.normalize(self.emb_px(f), dim=1)
            ei = self.emb_img(d.mean((2, 3)))
            out['emb_px1'], out['emb_px2'] = px[:B], px[B:]
            out['emb_img1'], out['emb_img2'] = ei[:B], ei[B:]
            out['feats1'] = [f[:B], f[:B], d[:B], d[:B]]
            out['feats2'] = [f[B:], f[B:], d[B:], d[B:]]
        return out


@torch.no_grad()
def export_weights(model, tail=True):
    """-> weights dict for quant/netgen.py (generate / run_ref): layer name -> dict(w, b, shift) as numpy int64 (+ 'mix')."""
    W = {}
    if model.chans.startswith('mix'):
        mi, bi = model.mix_int()
        W['mix'] = dict(m=mi.cpu().numpy().astype(np.int64), bias=int(bi), shift=MIX_SHIFT, hi=1020)
    for name, L in model.layers.items():
        w, b = L.affine()
        wi, bi, s = L.quantise(w, b)
        W[name] = dict(w=wi.cpu().numpy().astype(np.int64), b=bi.cpu().numpy().astype(np.int64), shift=int(s))
    if tail and model.glob[0].out_features % 4 == 0:      # float tail: outputs 0..9 pose (rot 3, dir 3, log scale, 3 log sigmas), 10..12 gravity
        W['tail'] = dict(src=model.deep_name, w1=model.glob[0].weight.detach().float().cpu().numpy(), b1=model.glob[0].bias.detach().float().cpu().numpy(),
                         w2=model.glob[2].weight.detach().float().cpu().numpy(), b2=model.glob[2].bias.detach().float().cpu().numpy())
    return W


def build_student(cfg):
    return StudentPairNet(cfg)


def count_student(model):
    tot = sum(p.numel() for p in model.parameters())
    enc = sum(p.numel() for p in model.layers.parameters())
    return {'total': tot, 'encoder': enc, 'heads': tot - enc, 'wasm_weights': ladder.n_weights(model.spec), 'macs': ladder.macs(model.spec)}
