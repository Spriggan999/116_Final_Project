"""Multi-task pair model: siamese encoder (feature pyramid) + pair neck + per-frame and pair heads.
Owner: encteacher. API: build_model(cfg) -> MultiTaskModel; register_encoder(name) for custom encoders.

Encoder contract (students plug in here):
    enc = ENCODERS[name](cfg)            # cfg = full config; read cfg.encoder
    enc.channels  -> list of 4 ints (strides 4, 8, 16, 32)
    enc(x)        -> [f4, f8, f16, f32]; x is [N,3,H,W], already normalised ((img - 0.45) / 0.225)
The encoder sees the image only (no intrinsics); intrinsics enter in the decoders.
"""
import importlib
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

ENCODERS = {}


def register_encoder(name):
    def deco(fn):
        ENCODERS[name] = fn
        return fn
    return deco


# ----------------------------------------------------------------------------- ConvNeXt
class LayerNorm2d(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class DropPath(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        keep = torch.rand(x.shape[0], 1, 1, 1, device=x.device) >= self.p
        return x * keep / (1 - self.p)


class CNBlock(nn.Module):
    def __init__(self, dim, ls_init=0.1, drop_path=0.0, k=7):
        super().__init__()
        self.conv_dw = nn.Conv2d(dim, dim, k, padding=k // 2, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.fc2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(torch.full((dim,), float(ls_init)))
        self.drop = DropPath(drop_path)

    def forward(self, x):
        y = self.conv_dw(x).permute(0, 2, 3, 1)
        y = self.fc2(F.gelu(self.fc1(self.norm(y)))) * self.gamma
        return x + self.drop(y.permute(0, 3, 1, 2))


class ConvNeXtEncoder(nn.Module):
    strides = (4, 8, 16, 32)

    def __init__(self, dims, depths, in_ch=3, ls_init=0.1, drop_path=0.0):
        super().__init__()
        self.channels = list(dims)
        self.stem = nn.Sequential(nn.Conv2d(in_ch, dims[0], 4, 4), LayerNorm2d(dims[0], eps=1e-6))
        rates = torch.linspace(0, drop_path, sum(depths)).tolist()
        self.downs = nn.ModuleList()
        self.stages = nn.ModuleList()
        k = 0
        for i, (d, n) in enumerate(zip(dims, depths)):
            self.downs.append(nn.Identity() if i == 0 else
                              nn.Sequential(LayerNorm2d(dims[i - 1], eps=1e-6), nn.Conv2d(dims[i - 1], d, 2, 2)))
            self.stages.append(nn.Sequential(*[CNBlock(d, ls_init, rates[k + j]) for j in range(n)]))
            k += n

    def forward(self, x):
        x = self.stem(x)
        out = []
        for down, stage in zip(self.downs, self.stages):
            x = stage(down(x))
            out.append(x)
        return out


@register_encoder('convnext')
def _convnext(cfg):
    e = cfg.encoder
    return ConvNeXtEncoder(e.dims, e.depths, e.get('in_ch', 3), e.get('ls_init', 0.1), e.get('drop_path', 0.0))


# ----------------------------------------------------------------------------- helpers
def coords_grid(B, h, w, device, dtype=torch.float32):
    y, x = torch.meshgrid(torch.arange(h, device=device, dtype=dtype), torch.arange(w, device=device, dtype=dtype), indexing='ij')
    return torch.stack([x, y], 0).unsqueeze(0).expand(B, 2, h, w)


def ray_map(K, h, w, H, W):
    """unit ray directions [B,3,h,w] for a map of size h x w covering an image H x W with intrinsics K [B,4]."""
    B = K.shape[0]
    g = coords_grid(B, h, w, K.device, K.dtype)
    u = (g[:, 0] + 0.5) * (W / w) - 0.5
    v = (g[:, 1] + 0.5) * (H / h) - 0.5
    x = (u - K[:, 2].view(B, 1, 1)) / K[:, 0].view(B, 1, 1)
    y = (v - K[:, 3].view(B, 1, 1)) / K[:, 1].view(B, 1, 1)
    r = torch.stack([x, y, torch.ones_like(x)], 1)
    return F.normalize(r, dim=1)


def warp(feat, flow):
    """sample feat at (grid + flow); flow in this map's pixel units"""
    B, _, h, w = feat.shape
    g = coords_grid(B, h, w, feat.device, flow.dtype) + flow
    gx = 2 * g[:, 0] / max(w - 1, 1) - 1
    gy = 2 * g[:, 1] / max(h - 1, 1) - 1
    return F.grid_sample(feat, torch.stack([gx, gy], -1).to(feat.dtype), mode='bilinear', padding_mode='zeros', align_corners=True)


def local_corr(a, b, r):
    """[B,(2r+1)^2,h,w] mean-over-channel correlation of a with b shifted by (dx,dy) in [-r,r]"""
    B, C, h, w = a.shape
    bp = F.pad(b, (r, r, r, r))
    out = []
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            out.append((a * bp[:, :, dy:dy + h, dx:dx + w]).mean(1))
    return torch.stack(out, 1)


def convex_up(x, mask, k=4):
    """RAFT convex upsampling. x [B,C,h,w], mask [B,9*k*k,h,w] -> [B,C,h*k,w*k]"""
    B, C, h, w = x.shape
    mask = torch.softmax(mask.view(B, 1, 9, k, k, h, w).float(), dim=2)
    xu = F.unfold(x.float(), 3, padding=1).view(B, C, 9, 1, 1, h, w)
    out = (mask * xu).sum(2)                                  # B,C,k,k,h,w
    return out.permute(0, 1, 4, 2, 5, 3).reshape(B, C, h * k, w * k)


def resize_to(x, size, mode='bilinear'):
    if x.shape[-2:] == tuple(size):
        return x
    return F.interpolate(x, size=tuple(size), mode=mode, align_corners=False if mode != 'nearest' else None)


def pos_enc(B, C, h, w, device, dtype):
    g = coords_grid(1, h, w, device, torch.float32)
    n = C // 4
    freq = torch.exp(torch.arange(n, device=device) * (-math.log(100.0) / max(n - 1, 1))).view(1, n, 1, 1)
    xs, ys = g[:, :1] * freq, g[:, 1:] * freq
    pe = torch.cat([xs.sin(), xs.cos(), ys.sin(), ys.cos()], 1)
    if pe.shape[1] < C:
        pe = F.pad(pe, (0, 0, 0, 0, 0, C - pe.shape[1]))
    return pe.to(dtype).expand(B, C, h, w)


def conv_head(cin, chid, cout, zero=False):
    last = nn.Conv2d(chid, cout, 1)
    if zero:
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
    return nn.Sequential(nn.Conv2d(cin, chid, 3, padding=1), nn.GELU(), last)


# ----------------------------------------------------------------------------- per-frame decoder
class DenseDecoder(nn.Module):
    """FPN to stride 4 (+ optional stride-2 refinement with an image skip, cfg.model.fine) + heads.
    Outputs are at full input resolution."""
    def __init__(self, ch, cfg):
        super().__init__()
        m = cfg.model
        D, Hd = m.dec_dim, m.head_dim
        self.f_canon = float(m.f_canon)
        self.n_sem = cfg.data.n_sem
        self.fine = bool(m.get('fine', False))
        self.lat = nn.ModuleList([nn.Conv2d(c, D, 1) for c in ch])
        self.smooth = nn.ModuleList([nn.Conv2d(D, D, 3, padding=1) for _ in ch[:-1]])
        self.trunk = nn.Sequential(CNBlock(D, 0.1), CNBlock(D, 0.1))
        if self.fine:          # stride-2 features: upsampled trunk + a shallow image stem (thin structures, sharp edges)
            C = max(32, D // 2)
            self.stem2 = nn.Sequential(nn.Conv2d(3, C, 3, stride=2, padding=1), nn.GELU(), nn.Conv2d(C, C, 3, padding=1), nn.GELU())
            self.red = nn.Conv2d(D, C, 1)
            self.fuse = nn.Sequential(nn.Conv2d(2 * C, C, 3, padding=1), nn.GELU(), CNBlock(C, 0.1, k=5))
            D, Hd = C, max(32, Hd // 2)
        self.up = 2 if self.fine else 4
        self.ray_proj = nn.Sequential(nn.Conv2d(4, D, 1), nn.GELU(), nn.Conv2d(D, D, 1))
        self.up_mask = conv_head(D, Hd, 9 * self.up * self.up)
        self.depth_rel = conv_head(D, Hd, 1)
        self.depth_geo = conv_head(D, Hd, 2)        # canonical log depth, log sigma
        self.normals = conv_head(D, Hd, 3)
        self.sem = conv_head(D, Hd, self.n_sem)
        self.inst = conv_head(D, Hd, 3)             # centre logit, offset x, y (/16 px)
        self.misc = conv_head(D, Hd, 2)             # sky logit, keypoint logit
        cg = ch[-1] + 3
        self.gravity = nn.Sequential(nn.Linear(cg, 2 * m.head_dim), nn.GELU(), nn.Linear(2 * m.head_dim, 3))

    def forward(self, feats, K, size, img=None):
        H, W = size
        p = self.lat[-1](feats[-1])
        for i in range(len(feats) - 2, -1, -1):
            p = self.smooth[i](self.lat[i](feats[i]) + resize_to(p, feats[i].shape[-2:]))
        t = self.trunk(p)
        dec_feat = t
        if self.fine:
            s2 = self.stem2(img)
            t = self.fuse(torch.cat([resize_to(self.red(t), s2.shape[-2:]), s2], 1))
        B, _, h, w = t.shape
        logf = torch.log(K[:, 0] * (320.0 / W) / self.f_canon).view(B, 1, 1, 1)
        rays = ray_map(K.float(), h, w, H, W)
        geo = t + self.ray_proj(torch.cat([rays, logf.expand(B, 1, h, w)], 1).to(t.dtype))
        mask = self.up_mask(t)
        dg = self.depth_geo(geo).float()
        dense = torch.cat([self.depth_rel(t).float(), dg, self.normals(geo).float()], 1)
        up = resize_to(convex_up(dense, mask, self.up), (H, W))
        bil = lambda x: resize_to(x.float(), (H, W))
        inst = bil(self.inst(t))
        misc = bil(self.misc(t))
        gfeat = torch.cat([feats[-1].mean((2, 3)).float(), logf.view(B, 1).float(),
                           (K[:, 2:3] / W - 0.5).float(), (K[:, 3:4] / H - 0.5).float()], 1)
        return {
            'depth_rel': up[:, 0:1],                               # log depth up to a per-image offset
            'depth_log': up[:, 1:2] + logf.float() + 1.0,          # metric log depth (metres); +1: e m prior
            'depth_logsig': up[:, 2:3].clamp(-6, 4) - 1.5,
            'normals': F.normalize(up[:, 3:6], dim=1, eps=1e-6),
            'sem': bil(self.sem(t)),
            'inst_center': inst[:, 0:1],
            'inst_offset': inst[:, 1:3] * 16.0,
            'sky': misc[:, 0:1], 'kp': misc[:, 1:2],
            'gravity': F.normalize(self.gravity(gfeat.to(self.gravity[0].weight.dtype)).float(), dim=1, eps=1e-6),
            'dec_feat': dec_feat,
        }


# ----------------------------------------------------------------------------- pair neck
class XBlock(nn.Module):
    def __init__(self, D, heads):
        super().__init__()
        self.h = heads
        self.n1, self.n2, self.n3 = nn.LayerNorm(D), nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv = nn.Linear(D, 3 * D)
        self.po = nn.Linear(D, D)
        self.q = nn.Linear(D, D)
        self.kv = nn.Linear(D, 2 * D)
        self.pc = nn.Linear(D, D)
        self.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))

    def _split(self, x):
        B, N, D = x.shape
        return x.view(B, N, self.h, D // self.h).transpose(1, 2)

    def forward(self, x, y):
        B, N, D = x.shape
        q, k, v = self.qkv(self.n1(x)).chunk(3, -1)
        a = F.scaled_dot_product_attention(self._split(q), self._split(k), self._split(v))
        x = x + self.po(a.transpose(1, 2).reshape(B, N, D))
        k, v = self.kv(y).chunk(2, -1)
        a = F.scaled_dot_product_attention(self._split(self.q(self.n2(x))), self._split(k), self._split(v))
        x = x + self.pc(a.transpose(1, 2).reshape(B, N, D))
        return x + self.mlp(self.n3(x))


class FlowRefine(nn.Module):
    def __init__(self, cfeat, cdim, hid, r):
        super().__init__()
        self.r = r
        self.proj = nn.Conv2d(cfeat, cdim, 1)
        self.ctx = nn.Conv2d(cfeat, hid, 1)
        cin = (2 * r + 1) ** 2 + hid + hid + 2
        self.net = nn.Sequential(nn.Conv2d(cin, hid * 2, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(hid * 2, hid, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(hid, hid, 3, padding=1), nn.GELU())
        self.delta = nn.Conv2d(hid, 2, 3, padding=1)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, fa, fb, flow, hprev, iters):
        """flow in this level's pixel units. Returns list of flows (one per iteration) and the hidden state."""
        a = F.normalize(self.proj(fa).float(), dim=1) * (self.proj.out_channels ** 0.5)
        b = F.normalize(self.proj(fb).float(), dim=1) * (self.proj.out_channels ** 0.5)
        ctx = self.ctx(fa)
        h = resize_to(hprev, fa.shape[-2:]).to(ctx.dtype) if hprev is not None else torch.zeros_like(ctx)
        flows = []
        for _ in range(iters):
            corr = local_corr(a, warp(b, flow.float()), self.r)
            h = self.net(torch.cat([corr.to(ctx.dtype), ctx, h, flow.to(ctx.dtype)], 1))
            flow = flow + self.delta(h).float()
            flows.append(flow)
        return flows, h


class PairNeck(nn.Module):
    def __init__(self, ch, cfg):
        super().__init__()
        m = cfg.model
        D = m.attn_dim
        self.D = D
        self.in16 = nn.Conv2d(ch[2] + ch[3], D, 1)
        self.blocks = nn.ModuleList([XBlock(D, m.attn_heads) for _ in range(m.attn_layers)])
        self.temp = nn.Parameter(torch.tensor(2.0))
        self.ref16 = nn.Sequential(nn.Conv2d(2 * D + 3, D, 3, padding=1), nn.GELU(), nn.Conv2d(D, m.flow_hid, 3, padding=1), nn.GELU())
        self.d16 = nn.Conv2d(m.flow_hid, 2, 3, padding=1)
        nn.init.zeros_(self.d16.weight); nn.init.zeros_(self.d16.bias)
        self.r8 = FlowRefine(ch[1], m.corr8_dim, m.flow_hid, m.corr_radius)
        self.r4 = FlowRefine(ch[0], m.corr4_dim, m.flow_hid, m.corr_radius)
        self.it8, self.it4 = m.iters8, m.iters4
        self.up_mask = conv_head(m.flow_hid, m.head_dim, 144)
        self.aux = conv_head(m.flow_hid, m.head_dim, 1 + cfg.data.n_status)   # log sigma, status logits
        P = m.pose_dim
        self.pose_conv = nn.Sequential(nn.Conv2d(2 * D + 2 + 3 + 3, P, 3, padding=1), nn.GELU(),
                                       nn.Conv2d(P, P, 3, stride=2, padding=1), nn.GELU(),
                                       nn.Conv2d(P, P, 3, padding=1), nn.GELU())
        self.pose_mlp = nn.Sequential(nn.Linear(2 * P + 1, 2 * P), nn.GELU(), nn.Linear(2 * P, 10))
        nn.init.zeros_(self.pose_mlp[-1].weight); nn.init.zeros_(self.pose_mlp[-1].bias)
        self.pose_v = int(m.get('pose_v', 1))
        if self.pose_v >= 2:
            # geometric head: per-cell bearing correspondences (normalised coordinates of p1 and p1 + flow), predicted validity
            # and sigma, plus a little appearance context; conv -> attention pooling -> MLP
            self.pose_ctx = nn.Conv2d(2 * D, 32, 1)
            self.pose_conv = nn.Sequential(nn.Conv2d(6 + 32, P, 3, padding=1), nn.GELU(),
                                           nn.Conv2d(P, P, 3, stride=2, padding=1), nn.GELU(),
                                           nn.Conv2d(P, P, 3, padding=1), nn.GELU(),
                                           nn.Conv2d(P, P, 3, stride=2, padding=1), nn.GELU())
            self.pose_att = nn.Conv2d(P, 1, 1)
        if self.pose_v == 3:
            # per-cell confidence for the differentiable Gauss-Newton solve (flow + predicted metric depth -> pose)
            self.pose_w = nn.Sequential(nn.Conv2d(6 + 32 + 2, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 1, 1))
            nn.init.zeros_(self.pose_w[-1].weight); nn.init.constant_(self.pose_w[-1].bias, 2.0)
        self.pose_epi = bool(m.get('pose_epi', False)) and self.pose_v == 3
        if self.pose_epi:
            # v2: gate between the GN direction and a depth-free epipolar direction (detached eigen-solve, parallax-weighted)
            self.epi_gate = nn.Linear(3, 1)
            nn.init.zeros_(self.epi_gate.weight); nn.init.zeros_(self.epi_gate.bias)

    def tokens(self, f16, f32):
        x = self.in16(torch.cat([f16, resize_to(f32, f16.shape[-2:])], 1))
        return x + pos_enc(x.shape[0], x.shape[1], x.shape[2], x.shape[3], x.device, x.dtype)

    def forward(self, fa, fb, K, size, depth=None):
        H, W = size
        B, _, h16, w16 = fa[2].shape
        a = self.tokens(fa[2], fa[3]).flatten(2).transpose(1, 2)
        b = self.tokens(fb[2], fb[3]).flatten(2).transpose(1, 2)
        for blk in self.blocks:
            a, b = blk(a, b), blk(b, a)
        # global correlation -> soft-argmax flow at stride 16
        an, bn = F.normalize(a.float(), dim=-1), F.normalize(b.float(), dim=-1)
        prob = torch.softmax(torch.einsum('bnd,bmd->bnm', an, bn) * (self.temp.float().exp().clamp(max=100.0)), -1)
        g = coords_grid(B, h16, w16, a.device).flatten(2).transpose(1, 2)            # B,N,2
        conf = prob.amax(-1).view(B, 1, h16, w16)
        flow16 = (torch.einsum('bnm,bmc->bnc', prob, g) - g).transpose(1, 2).reshape(B, 2, h16, w16)
        a2 = a.transpose(1, 2).reshape(B, -1, h16, w16)
        b2 = b.transpose(1, 2).reshape(B, -1, h16, w16)
        bw = warp(b2.float(), flow16).to(a2.dtype)
        h = self.ref16(torch.cat([a2, bw, flow16.to(a2.dtype), conf.to(a2.dtype)], 1))
        flow16 = flow16 + self.d16(h).float()
        s16 = (W / w16, H / h16)
        scale = lambda f, s: f * torch.tensor(s, device=f.device, dtype=f.dtype).view(1, 2, 1, 1)
        flows = [scale(flow16, s16)]                                                 # all in full-res pixels
        # stride 8
        h8, w8 = fa[1].shape[-2:]
        f8 = resize_to(flow16, (h8, w8)) * torch.tensor([w8 / w16, h8 / h16], device=a.device).view(1, 2, 1, 1)
        fl8, h = self.r8(fa[1], fb[1], f8, h, self.it8)
        flows += [scale(f, (W / w8, H / h8)) for f in fl8]
        # stride 4
        h4, w4 = fa[0].shape[-2:]
        f4 = resize_to(fl8[-1], (h4, w4)) * torch.tensor([w4 / w8, h4 / h8], device=a.device).view(1, 2, 1, 1)
        fl4, h = self.r4(fa[0], fb[0], f4, h, self.it4)
        flows += [scale(f, (W / w4, H / h4)) for f in fl4[:-1]]
        full = resize_to(convex_up(scale(fl4[-1], (W / w4, H / h4)), self.up_mask(h), 4), (H, W))
        flows.append(full)
        aux = resize_to(self.aux(h).float(), (H, W))
        # pose
        gn = None
        if self.pose_v >= 2:
            Kf = K.float()
            g8 = coords_grid(B, h8, w8, a.device)
            u1 = (g8[:, 0] + 0.5) * (W / w8) - 0.5
            v1 = (g8[:, 1] + 0.5) * (H / h8) - 0.5
            f8d = F.adaptive_avg_pool2d(full.detach(), (h8, w8))
            fxv, fyv, cxv, cyv = [Kf[:, j].view(B, 1, 1) for j in range(4)]
            x1, y1 = (u1 - cxv) / fxv, (v1 - cyv) / fyv
            dx, dy = f8d[:, 0] / fxv, f8d[:, 1] / fyv
            auxd = F.adaptive_avg_pool2d(aux.detach(), (h8, w8))
            pv = torch.softmax(auxd[:, 1:], 1)[:, 0]
            geo = torch.stack([x1, y1, dx * 20, dy * 20, pv, auxd[:, 0] * 0.3], 1)
            ctx = resize_to(self.pose_ctx(torch.cat([a2, b2], 1)), (h8, w8))
            p = self.pose_conv(torch.cat([geo.to(ctx.dtype), ctx], 1))
            att = torch.softmax(self.pose_att(p).float().flatten(2), -1).view(B, 1, p.shape[2], p.shape[3])
            logf = torch.log(K[:, 0:1] * (320.0 / W) / 100.0).to(p.dtype)
            o = self.pose_mlp(torch.cat([(p.float() * att).sum((2, 3)).to(p.dtype), p.mean((2, 3)), logf], 1)).float()
            if self.pose_v == 3 and depth is not None:
                dl, dls = depth
                d8 = torch.exp(F.adaptive_avg_pool2d(dl.detach().float(), (h8, w8))[:, 0]).clamp(0.05, 500.0)
                ds8 = F.adaptive_avg_pool2d(dls.detach().float(), (h8, w8))
                wl = self.pose_w(torch.cat([geo.to(ctx.dtype), ctx, ds8.to(ctx.dtype), torch.log(d8).unsqueeze(1).to(ctx.dtype) * 0.3], 1)).float()[:, 0]
                wgt = torch.sigmoid(wl) * pv.float() * torch.exp(-auxd[:, 0].float().clamp(-3, 3))     # confidence x P(valid) / sigma
                with torch.autocast('cuda', enabled=False):
                    Rp, tp = gn_pose(x1.flatten(1), y1.flatten(1), (x1 + dx).flatten(1), (y1 + dy).flatten(1), d8.flatten(1), wgt.flatten(1) + 1e-6)
                gn = (-_so3_log(Rp), -torch.einsum('bji,bj->bi', Rp, tp))            # (rotvec, t) of T_c1_c2 = inverse of (Rp, tp)
                if self.pose_epi:
                    with torch.autocast('cuda', enabled=False):
                        t_epi, feat = epipolar_dir(Rp.detach(), x1.flatten(1), y1.flatten(1), (x1 + dx).flatten(1), (y1 + dy).flatten(1), wgt.detach().flatten(1))
                        gdir = F.normalize(gn[1], dim=1, eps=1e-9)
                        t_epi = t_epi * torch.where((t_epi * gdir).sum(1, keepdim=True) < 0, -1.0, 1.0)
                        a_ = torch.sigmoid(self.epi_gate(torch.cat([feat, logf.float()], 1)))
                        tnorm = gn[1].norm(dim=1, keepdim=True)
                        gn = (gn[0], F.normalize(a_ * t_epi + (1 - a_) * gdir, dim=1, eps=1e-9) * tnorm)
        else:
            rays = ray_map(K.float(), h16, w16, H, W).to(a2.dtype)
            fl = resize_to(fl8[-1].detach(), (h16, w16)) * (w16 / w8)
            p = self.pose_conv(torch.cat([a2, b2, (fl / w16 * 4).to(a2.dtype), conf.to(a2.dtype), rays,
                                          torch.zeros_like(rays[:, :2])], 1))
            logf = torch.log(K[:, 0:1] * (320.0 / W) / 100.0).to(p.dtype)
            o = self.pose_mlp(torch.cat([p.mean((2, 3)), p.amax((2, 3)), logf], 1)).float()
        if gn is not None:          # Gauss-Newton solution + learned residual (zero at init)
            rot = gn[0] + o[:, 0:3] * 0.02
            tn = gn[1].norm(dim=1, keepdim=True)
            tdir = F.normalize(gn[1] / (tn + 1e-3) + o[:, 3:6] * 0.2 + torch.tensor([0., 0., 1e-4], device=o.device), dim=1, eps=1e-6)
            lsc = torch.log(tn[:, 0] + 1e-4) + o[:, 6]
        else:
            rot = o[:, 0:3] * 0.05
            tdir = F.normalize(o[:, 3:6] + torch.tensor([0., 0., 1e-3], device=o.device), dim=1, eps=1e-6)
            lsc = o[:, 6] - 3.0                                  # prior e^-3 = 5 cm
        return {
            'flows': flows, 'flow': full,
            'flow_logsig': aux[:, 0:1].clamp(-6, 6),
            'status': aux[:, 1:],
            'pose_rot': rot,                                    # axis-angle of T_c1_c2, rad
            'pose_dir': tdir,
            'pose_logscale': lsc,                               # log |t| (metres)
            'pose_logsig': torch.stack([o[:, 7] - 4.0, o[:, 8] - 1.0, o[:, 9]], 1).clamp(-9, 4),  # rot, dir, scale
        }


# ----------------------------------------------------------------------------- differentiable pose solve
@torch.no_grad()
def epipolar_dir(Rp, x1, y1, x2, y2, w):
    """depth-free translation direction of T_c1_c2 given the rotation Rp (X2 = Rp X1 + tp): tp is orthogonal to every
    n_i = (Rp x1_i) x x2_i, so tp = smallest eigenvector of sum w_i n_i n_i^T. |n_i| grows with parallax, so large-parallax
    cells dominate. Returns unit t of T_c1_c2 (= -Rp^T tp, sign undetermined) [B,3] and gate features [B,2]
    (log eigenvalue ratio smallest/middle = conditioning, log mean weighted |n|^2 = parallax strength)."""
    a = torch.stack([x1, y1, torch.ones_like(x1)], -1).double()
    b = torch.stack([x2, y2, torch.ones_like(x2)], -1).double()
    n = torch.cross(torch.einsum('bij,bnj->bni', Rp.double(), a), b, dim=-1)
    wd = w.double()
    M = torch.einsum('bn,bni,bnj->bij', wd, n, n) / wd.sum(1).clamp(min=1e-9).view(-1, 1, 1)
    M = M + 1e-14 * torch.eye(3, device=M.device, dtype=M.dtype)
    ev, V = torch.linalg.eigh(M)
    tp = V[:, :, 0]
    t = -torch.einsum('bji,bj->bi', Rp.double(), tp)
    feat = torch.stack([torch.log(ev[:, 0].clamp(min=1e-14) / ev[:, 1].clamp(min=1e-14)) * 0.1,
                        torch.log(ev.sum(1).clamp(min=1e-14)) * 0.1 + 1.0], 1)
    return F.normalize(t, dim=1).float(), feat.float()


def _so3_exp(r):
    ang = r.norm(dim=1, keepdim=True).clamp(min=1e-8)
    a = r / ang
    z = torch.zeros_like(a[:, 0])
    Kx = torch.stack([z, -a[:, 2], a[:, 1], a[:, 2], z, -a[:, 0], -a[:, 1], a[:, 0], z], 1).view(-1, 3, 3)
    s, c = torch.sin(ang).view(-1, 1, 1), torch.cos(ang).view(-1, 1, 1)
    return torch.eye(3, device=r.device, dtype=r.dtype).unsqueeze(0) + s * Kx + (1 - c) * (Kx @ Kx)


def _so3_log(R):
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    ang = torch.acos(((tr - 1) / 2).clamp(-1 + 1e-7, 1 - 1e-7))
    vee = torch.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1)
    k = torch.where(ang < 1e-3, 0.5 + ang ** 2 / 12, ang / (2 * torch.sin(ang).clamp(min=1e-7)))
    return vee * k.unsqueeze(1)


def gn_pose(x1, y1, x2, y2, depth, w, iters=3, damp=1e-3, huber=0.03):
    """Weighted Gauss-Newton on reprojection: find (Rp, tp) with X2 = Rp X1 + tp, X1 = depth * (x1, y1, 1), such that
    proj(X2) = (x2, y2). All inputs [B,N] in normalised image coordinates / metres; w >= 0. Differentiable.
    Far points (small 1/depth) constrain the rotation only, as they should. Returns Rp [B,3,3], tp [B,3]."""
    B = x1.shape[0]
    X = torch.stack([x1 * depth, y1 * depth, depth], -1)
    Rp = torch.eye(3, device=x1.device, dtype=x1.dtype).unsqueeze(0).repeat(B, 1, 1)
    tp = torch.zeros(B, 3, device=x1.device, dtype=x1.dtype)
    eye6 = torch.eye(6, device=x1.device, dtype=x1.dtype).unsqueeze(0)
    for _ in range(iters):
        Xp = torch.einsum('bij,bnj->bni', Rp, X) + tp.unsqueeze(1)
        Z = Xp[..., 2].clamp(min=0.02)
        iz = 1.0 / Z
        px, py = Xp[..., 0] * iz, Xp[..., 1] * iz
        r = torch.stack([x2 - px, y2 - py], -1)
        zero = torch.zeros_like(iz)
        Jt = torch.stack([torch.stack([iz, zero, -px * iz], -1), torch.stack([zero, iz, -py * iz], -1)], -2)       # B,N,2,3
        Xx, Xy, Xz = Xp[..., 0], Xp[..., 1], Xp[..., 2]
        nsk = torch.stack([torch.stack([zero, Xz, -Xy], -1), torch.stack([-Xz, zero, Xx], -1), torch.stack([Xy, -Xx, zero], -1)], -2)   # -[X']x
        J = torch.cat([Jt @ nsk, Jt], -1)                                                                          # B,N,2,6
        rob = 1.0 / (1.0 + (r.detach() ** 2).sum(-1) / huber ** 2)
        ww = (w * rob * (Xp[..., 2] > 0.02)).unsqueeze(-1).unsqueeze(-1)
        Hm = torch.einsum('bnij,bnik->bjk', J * ww, J)
        g = torch.einsum('bnij,bni->bj', J * ww, r)
        Hm = Hm + damp * torch.diag_embed(torch.diagonal(Hm, dim1=1, dim2=2)) + 1e-6 * eye6
        d = torch.linalg.solve(Hm, g.unsqueeze(-1))[..., 0]
        d = torch.cat([d[:, :3].clamp(-0.5, 0.5), d[:, 3:].clamp(-2, 2)], 1)
        dR = _so3_exp(d[:, :3])
        Rp = dR @ Rp
        tp = torch.einsum('bij,bj->bi', dR, tp) + d[:, 3:]
    return Rp, tp


# ----------------------------------------------------------------------------- full model
class MultiTaskModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        e = cfg.encoder
        if e.get('module'):
            importlib.import_module(e.module)
        self.encoder = ENCODERS[e.name](cfg)
        ch = list(self.encoder.channels)
        assert len(ch) == 4, 'encoder must return 4 pyramid levels (strides 4, 8, 16, 32)'
        self.channels = ch
        self.dense = DenseDecoder(ch, cfg)
        self.neck = PairNeck(ch, cfg)
        m = cfg.model
        self.emb_px = nn.Sequential(nn.Conv2d(ch[1] + ch[2], 2 * m.emb_px, 1), nn.GELU(), nn.Conv2d(2 * m.emb_px, m.emb_px, 1))
        self.emb_img = nn.Sequential(nn.Linear(ch[3], 2 * m.emb_img), nn.GELU(), nn.Linear(2 * m.emb_img, m.emb_img))
        self.decode_frame2 = bool(m.get('decode_frame2', False))
        self.register_buffer('mean', torch.tensor(0.45))
        self.register_buffer('std', torch.tensor(0.225))

    def encode(self, img):
        """img in 0..1 -> pyramid [f4, f8, f16, f32]"""
        return self.encoder((img - self.mean) / self.std)

    def embed(self, feats):
        px = self.emb_px(torch.cat([feats[1], resize_to(feats[2], feats[1].shape[-2:])], 1)).float()
        return F.normalize(px, dim=1), self.emb_img(feats[3].mean((2, 3))).float()

    def forward_single(self, img, K):
        feats = self.encode(img)
        out = self.dense(feats, K, img.shape[-2:], (img - self.mean) / self.std)
        out['feats1'] = feats
        return out

    def forward(self, img1, img2, K, decode_frame2=None):
        B = img1.shape[0]
        size = img1.shape[-2:]
        feats = self.encode(torch.cat([img1, img2], 0))
        f1 = [f[:B] for f in feats]
        f2 = [f[B:] for f in feats]
        out = self.dense(f1, K, size, (img1 - self.mean) / self.std)
        if self.decode_frame2 if decode_frame2 is None else decode_frame2:
            out.update({k + '2': v for k, v in self.dense(f2, K, size, (img2 - self.mean) / self.std).items()})
        out.update(self.neck(f1, f2, K, size, depth=(out['depth_log'], out['depth_logsig'])))
        out['emb_px1'], out['emb_img1'] = self.embed(f1)
        out['emb_px2'], out['emb_img2'] = self.embed(f2)
        out['feats1'], out['feats2'] = f1, f2
        return out


def count_params(model):
    tot = sum(p.numel() for p in model.parameters())
    enc = sum(p.numel() for p in model.encoder.parameters())
    return {'total': tot, 'encoder': enc, 'heads': tot - enc}


def build_model(cfg):
    builder = cfg.model.get('builder')
    if builder:
        return getattr(importlib.import_module(cfg.model.module), builder)(cfg)
    model = MultiTaskModel(cfg)
    pre = cfg.encoder.get('pretrained')
    if pre:
        from lib.pretrained import load_pretrained_encoder
        load_pretrained_encoder(model.encoder, pre)
    return model
