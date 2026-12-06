"""H-Net-style dynamic-chunking ViT for per-frame camera motion (arXiv 2507.07955, applied to image patches).

    image pair (2, 120, 160) -> 4x4 patches = 1200 "byte" tokens (D0), visited in serpentine order
    encoder E0: ConvBlocks on the 30x40 grid, RMSNorm
    routing:    q = Wq x, k = Wk x,  p_t = 1/2 (1 - cos(q_t, k_{t-1})),  p_0 = 1,  b_t = [p_t >= 0.5]
    chunk:      keep the boundary tokens (at most KMAX, highest p), in sequence order
    main M:     width D1 (D0 features + a shared learned vector), [IMU token, CLS token, chunks], Transformer, RMSNorm
    dechunk:    EMA  zbar_j = P_j zhat_j + (1 - P_j) zbar_{j-1};  each token takes its latest chunk;
                times STE(c_t), c_t = p_t if b_t else 1 - p_t;  truncate to D0;  + Linear(xhat) (init 0)
    decoder D0: ConvBlocks, RMSNorm
    head:       [mean decoder token, IMU token, CLS token] -> MLP -> (vel 3 m/s, rot 3 rad/s), camera k-1 axes
    loss:       Huber + ALPHA * ratio loss, L_ratio = N/(N-1) ((N-1) F G + (1-F)(1-G)), F = mean b, G = mean p
Every op is one the C++ runtime implements: Linear, RMSNorm, depthwise 3x3 conv, tanh-GELU, softmax attention.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

GH, GW, PATCH = 30, 40, 4
T = GH * GW


def serpentine():
    """Sequence position -> grid index (row-major), rows alternating direction: neighbours stay adjacent."""
    order = []
    for r in range(GH):
        cols = range(GW) if r % 2 == 0 else range(GW - 1, -1, -1)
        order += [r * GW + c for c in cols]
    return torch.tensor(order)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d)); self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.w


class MLP(nn.Module):
    def __init__(self, d, mult=4):
        super().__init__()
        self.fc1 = nn.Linear(d, mult * d); self.fc2 = nn.Linear(mult * d, d)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x), approximate='tanh'))


class ConvBlock(nn.Module):
    """x + DWConv3x3(norm x); x + MLP(norm x), on (B, GH, GW, D). Dropout on the residual branches (training only)."""
    def __init__(self, d, drop=0.0):
        super().__init__()
        self.n1 = RMSNorm(d); self.dw = nn.Conv2d(d, d, 3, padding=1, groups=d); self.n2 = RMSNorm(d); self.mlp = MLP(d)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        y = self.dw(self.n1(x).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        x = x + self.drop(y)
        return x + self.drop(self.mlp(self.n2(x)))


class AttnBlock(nn.Module):
    def __init__(self, d, heads, drop=0.0):
        super().__init__()
        self.h = heads; self.n1 = RMSNorm(d); self.qkv = nn.Linear(d, 3 * d); self.proj = nn.Linear(d, d)
        self.n2 = RMSNorm(d); self.mlp = MLP(d); self.drop = nn.Dropout(drop)

    def forward(self, x, mask):
        B, L, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        am = mask[:, None, None, :] if mask.dim() == 2 else mask                     # key mask, or (B, 1, Lq, Lk)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=am)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, L, D)))
        return x + self.drop(self.mlp(self.n2(x)))


class HNetViT(nn.Module):
    def __init__(self, d0=64, d1=256, enc=2, main=6, dec=2, heads=8, n_target=6.0, kmax=400, drop=0.0):
        super().__init__()
        self.d0, self.d1, self.n_target, self.kmax = d0, d1, n_target, kmax
        self.register_buffer('order', serpentine(), persistent=False)
        self.patch = nn.Linear(2 * PATCH * PATCH, d0)
        self.pos = nn.Parameter(torch.randn(T, d0) * 0.02)
        self.enc = nn.ModuleList(ConvBlock(d0, drop) for _ in range(enc)); self.enc_norm = RMSNorm(d0)
        self.wq = nn.Linear(d0, d0, bias=False); self.wk = nn.Linear(d0, d0, bias=False)
        self.expand = nn.Parameter(torch.zeros(d1 - d0))                 # shared vector appended to reach D1
        self.imu = nn.Sequential(nn.Linear(20 * 6 + 1, d1), nn.GELU(approximate='tanh'), nn.Linear(d1, d1))
        self.cls = nn.Parameter(torch.randn(d1) * 0.02)
        self.main = nn.ModuleList(AttnBlock(d1, heads, drop) for _ in range(main)); self.main_norm = RMSNorm(d1)
        self.resid = nn.Linear(d0, d0); nn.init.zeros_(self.resid.weight); nn.init.zeros_(self.resid.bias)
        self.dec = nn.ModuleList(ConvBlock(d0, drop) for _ in range(dec)); self.dec_norm = RMSNorm(d0)
        self.head = nn.Sequential(nn.Linear(d0 + 2 * d1, 256), nn.GELU(approximate='tanh'), nn.Linear(256, 6))

    # ---- inputs -------------------------------------------------------------------------------------------------
    @staticmethod
    def normalize_images(img):
        """uint8 (B, 2, 120, 160) -> float, the pair normalized jointly (zero mean, unit std): exposure-invariant."""
        x = img.float()
        m = x.mean((1, 2, 3), keepdim=True); s = x.std((1, 2, 3), keepdim=True) + 1.0
        return (x - m) / s

    @staticmethod
    def imu_features(imu, fx):
        """imu (B, 20, 6) [ax ay az gx gy gz] body frame, fx = focal / width -> (B, 121)."""
        a = imu[..., :3] / 9.81; g = imu[..., 3:]
        return torch.cat([torch.cat([a, g], -1).flatten(1), (fx[:, None] - 0.37) * 10], 1)

    # ---- forward ------------------------------------------------------------------------------------------------
    def forward(self, img, imu, fx):
        B = img.shape[0]
        x = self.normalize_images(img)
        x = x.view(B, 2, GH, PATCH, GW, PATCH).permute(0, 2, 4, 1, 3, 5).reshape(B, GH, GW, 2 * PATCH * PATCH)
        x = self.patch(x) + self.pos.view(GH, GW, -1)
        for blk in self.enc:
            x = blk(x)
        xh = self.enc_norm(x).reshape(B, T, -1)[:, self.order]                       # (B, T, D0), sequence order

        # routing
        q = F.normalize(self.wq(xh).float(), dim=-1); k = F.normalize(self.wk(xh).float(), dim=-1)
        cos = (q[:, 1:] * k[:, :-1]).sum(-1)
        p = torch.cat([torch.ones(B, 1, device=x.device), 0.5 * (1 - cos)], 1).clamp(0, 1)   # (B, T)
        b = p >= 0.5
        # cap at KMAX boundaries (highest p) so the main network's cost is bounded
        keep = b.clone()
        over = b.sum(1) > self.kmax
        if over.any():
            score = torch.where(b, p, torch.full_like(p, -1.0))
            kth = score.topk(self.kmax, dim=1).values[:, -1:]
            keep = torch.where(over[:, None], b & (score >= kth), b)
        count = keep.sum(1)
        L = int(count.max())
        sel = torch.argsort((~keep).to(torch.int8), dim=1, stable=True)[:, :L]        # kept positions, in order
        cmask = torch.arange(L, device=x.device)[None] < count[:, None]
        xs = torch.gather(xh, 1, sel[..., None].expand(-1, -1, self.d0))
        Ps = torch.gather(p, 1, sel)

        # main network on [IMU, CLS, chunks]
        z = torch.cat([xs, self.expand.to(xs.dtype).expand(B, L, -1)], -1)
        it = self.imu(self.imu_features(imu, fx)).to(z.dtype)
        z = torch.cat([it[:, None], self.cls.to(z.dtype).expand(B, 1, -1), z], 1)
        mask = torch.cat([torch.ones(B, 2, dtype=torch.bool, device=x.device), cmask], 1)
        for blk in self.main:
            z = blk(z, mask)
        z = self.main_norm(z)
        zi, zc, zh = z[:, 0], z[:, 1], z[:, 2:]

        # dechunk: EMA over chunks (as a matrix), upsample to the latest chunk, confidence STE
        Pf = Ps.float().masked_fill(~cmask, 1.0)
        lq = torch.log1p(-Pf.clamp(max=1 - 1e-6)) * cmask
        S = lq.cumsum(1)                                                               # S_j = sum_{r<=j} log(1-P_r)
        A = torch.exp((S[:, :, None] - S[:, None, :]).clamp(max=0)) * Pf[:, None, :]
        A = A * torch.tril(torch.ones(L, L, device=x.device, dtype=torch.bool)) * cmask[:, None, :]
        zbar = torch.bmm(A, zh.float())                                                # (B, L, D1)
        cidx = (keep.long().cumsum(1) - 1).clamp(min=0)
        zt = torch.gather(zbar, 1, cidx[..., None].expand(-1, -1, self.d1))[..., :self.d0]
        c = torch.where(keep, p, 1 - p)
        zt = zt * (c + (1 - c).detach())[..., None]
        zz = zt.to(xh.dtype) + self.resid(xh)

        inv = torch.empty_like(self.order); inv[self.order] = torch.arange(T, device=x.device)
        y = zz[:, inv].reshape(B, GH, GW, self.d0)
        for blk in self.dec:
            y = blk(y)
        y = self.dec_norm(y).mean((1, 2))
        feat = torch.cat([y, zi, zc], -1)
        out = self.head(feat).float()

        Fb = b.float().mean(1); G = p.mean(1); N = self.n_target
        ratio = (N / (N - 1) * ((N - 1) * Fb * G + (1 - Fb) * (1 - G))).mean()
        stats = dict(chunks=count.float().mean(), F=Fb.mean(), G=G.mean(), feat=feat)
        return out[:, :3], out[:, 3:], ratio, stats


class TemporalHNet(nn.Module):
    """HNetViT per frame -> feature (D0 + 2 D1 -> DT) -> causal Transformer over the last W frames -> (vel, rot).

    Windows are right-aligned: token i of a window of length l has position W - l + i, the current frame W - 1.
    At inference the window is the last min(W, k) frame pairs, so training and inference see the same positions.
    """
    def __init__(self, window=16, dt_dim=256, t_layers=3, t_heads=8, **backbone):
        super().__init__()
        self.window = window
        self.backbone = HNetViT(**backbone)
        d = backbone.get('d0', 64) + 2 * backbone.get('d1', 256)
        self.inp = nn.Linear(d, dt_dim)
        self.tpos = nn.Parameter(torch.randn(window, dt_dim) * 0.02)
        self.t = nn.ModuleList(AttnBlock(dt_dim, t_heads, backbone.get('drop', 0.0)) for _ in range(t_layers)); self.t_norm = RMSNorm(dt_dim)
        self.out = nn.Sequential(nn.Linear(dt_dim, 256), nn.GELU(approximate='tanh'), nn.Linear(256, 6))

    def temporal(self, f, valid):
        """f (B, W, DT) right-aligned features, valid (B, W) bool -> (B, W, 6); causal within the window."""
        B, W, _ = f.shape
        x = f + self.tpos[-W:]
        causal = torch.tril(torch.ones(W, W, dtype=torch.bool, device=f.device))
        mask = causal[None] & valid[:, None, :]                                          # (B, W(query), W(key))
        mask = mask | torch.eye(W, dtype=torch.bool, device=f.device)[None]              # padded queries see themselves
        for blk in self.t:
            x = blk(x, mask[:, None])
        return self.out(self.t_norm(x)).float()

    def forward(self, img, imu, fx, B, W):
        """img/imu/fx stacked as (B * W) frame pairs, window-major -> vel, rot (B, W, 3), ratio, stats."""
        if not any(p.requires_grad for p in self.backbone.parameters()):
            self.backbone.eval()
            with torch.no_grad():
                v0, r0, ratio, st = self.backbone(img, imu, fx)
        else:
            v0, r0, ratio, st = self.backbone(img, imu, fx)
        f = self.inp(st['feat']).view(B, W, -1)
        o = self.temporal(f, torch.ones(B, W, dtype=torch.bool, device=f.device))
        return o[..., :3], o[..., 3:], ratio, dict(st, v0=v0.view(B, W, 3), r0=r0.view(B, W, 3))
