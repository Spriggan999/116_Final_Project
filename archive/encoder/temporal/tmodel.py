"""Temporal teacher (owner: enctemporal): v3b MultiTaskModel + a recurrent state over the bottleneck (stride 16).

Per frame k:
  pyramid f = encoder(img_k)                                    (v3b ConvNeXt, [f4, f8, f16, f32])
  x_k = proj([f16, up(f32)]) + imu_embed(gyro rotation k-1 -> k, availability flag)
  h_prev = rotation-warp of h_{k-1} into camera k (infinite-depth homography K R K^-1 from the gyro / given rotation;
           cells that come from outside the previous view get the learned initial state)
  h_k = ConvGRU(x_k, h_prev)                                    (state: S channels at stride 16)
  fused pyramid: f8 + A8(up h), f16 + A16(h), f32 + A32(pool h)  (adapters zero-initialised -> starts exactly as v3b)
  motion head on h_k: camera-frame velocity direction, ln speed (m/s), gravity direction, each with a ln sigma.
The v3b dense decoder and pair neck run on the fused pyramids (pairs k, k+1), so every v3b output is available per frame.
Embeddings for downstream use: the fused pyramid (same shapes as v3b) and the state h_k.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from lib.model import resize_to, LayerNorm2d


class ConvGRU(nn.Module):
    def __init__(self, cin, S, k=3):
        super().__init__()
        self.zr = nn.Conv2d(cin + S, 2 * S, k, padding=k // 2)
        self.q = nn.Conv2d(cin + S, S, k, padding=k // 2)
        self.zr2 = nn.Conv2d(cin + S, 2 * S, (1, 5), padding=(0, 2))     # wider context (separable 5x5 as 1x5 + 5x1)
        self.q2 = nn.Conv2d(cin + S, S, (5, 1), padding=(2, 0))
        nn.init.constant_(self.zr.bias[:S], -1.0)                       # start with a slowly changing state (z small = keep h)

    def forward(self, x, h):
        hx = torch.cat([h, x], 1)
        zr = torch.sigmoid(self.zr(hx) + self.zr2(hx))
        z, r = zr.chunk(2, 1)
        q = torch.tanh(self.q(torch.cat([r * h, x], 1)) + self.q2(torch.cat([r * h, x], 1)))
        return (1 - z) * h + z * q


def rot_warp(h, R, K, H, W, init):
    """h [B,S,h,w] in camera k-1 -> camera k. R [B,3,3] = R_{k-1,k} (pose of camera k in camera k-1). K [B,4] full-res."""
    B, S, hh, ww = h.shape
    sx, sy = ww / W, hh / H
    fx, fy = K[:, 0] * sx, K[:, 1] * sy
    cx, cy = (K[:, 2] + 0.5) * sx - 0.5, (K[:, 3] + 0.5) * sy - 0.5
    yy, xx = torch.meshgrid(torch.arange(hh, device=h.device, dtype=torch.float32), torch.arange(ww, device=h.device, dtype=torch.float32), indexing='ij')
    ray = torch.stack([(xx.unsqueeze(0) - cx.view(B, 1, 1)) / fx.view(B, 1, 1), (yy.unsqueeze(0) - cy.view(B, 1, 1)) / fy.view(B, 1, 1),
                       torch.ones(B, hh, ww, device=h.device)], -1)                      # B,h,w,3 in camera k
    r1 = torch.einsum('bij,bhwj->bhwi', R.float(), ray)                                  # in camera k-1
    z = r1[..., 2].clamp(min=1e-3)
    u = r1[..., 0] / z * fx.view(B, 1, 1) + cx.view(B, 1, 1)
    v = r1[..., 1] / z * fy.view(B, 1, 1) + cy.view(B, 1, 1)
    ok = ((r1[..., 2] > 1e-3) & (u > -0.5) & (u < ww - 0.5) & (v > -0.5) & (v < hh - 0.5)).unsqueeze(1).to(h.dtype)
    g = torch.stack([(u + 0.5) / ww * 2 - 1, (v + 0.5) / hh * 2 - 1], -1)
    hw = F.grid_sample(h.float(), g, mode='bilinear', padding_mode='border', align_corners=False).to(h.dtype)
    return ok * hw + (1 - ok) * init.to(h.dtype)


class TemporalTeacher(nn.Module):
    def __init__(self, base, S=128, motion_hid=256):
        super().__init__()
        self.base = base
        ch = base.channels
        self.S = S
        self.inp = nn.Sequential(nn.Conv2d(ch[2] + ch[3], S, 1), LayerNorm2d(S, eps=1e-6))
        self.imu = nn.Linear(4, S)
        # flow front-end input (v2): pooled flow k-1 -> k from the v3b neck on RAW features (no grad), its gyro-derotated part
        # (parallax: translation evidence), ln sigma, P(valid), availability flag
        self.flow_in = nn.Sequential(nn.Conv2d(9, S, 3, padding=1), nn.GELU(), nn.Conv2d(S, S, 1))
        self.gru = ConvGRU(S, S)
        self.h0 = nn.Parameter(torch.zeros(1, S, 1, 1))
        self.a8, self.a16, self.a32 = nn.Conv2d(S, ch[1], 1), nn.Conv2d(S, ch[2], 1), nn.Conv2d(S, ch[3], 1)
        for m in (self.a8, self.a16, self.a32):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        self.att = nn.Conv2d(S, 1, 1)
        self.motion = nn.Sequential(nn.Linear(14 * S + 3, motion_hid), nn.GELU(), nn.Linear(motion_hid, motion_hid), nn.GELU(),
                                    nn.Linear(motion_hid, 10))      # dir3, ln speed, ln sig dir (chord), ln sig speed, grav3, ln sig grav (rad)

    def add_cov(self, k=3):
        self.cov = CovHead(self.base.cfg.model.dec_dim, self.S, k)
        return self

    # -------------------------------------------------------------------------------------------------------------- core
    @torch.no_grad()
    def flow_feat(self, fa, fb, K, H, W, R, hh, ww):
        """raw pyramids of frames a, b (lists [N,...]), K [N,4], R [N,3,3] = R_{a,b} (identity if unknown) -> [N,7,hh,ww]"""
        o = self.base.neck(fa, fb, K, (H, W), depth=None)
        fl = F.adaptive_avg_pool2d(o['flow'].float(), (hh, ww))
        ls = F.adaptive_avg_pool2d(o['flow_logsig'].float(), (hh, ww))
        pv = F.adaptive_avg_pool2d(torch.softmax(o['status'].float(), 1)[:, 0:1], (hh, ww))
        N = fl.shape[0]
        yy, xx = torch.meshgrid(torch.arange(hh, device=fl.device, dtype=torch.float32), torch.arange(ww, device=fl.device, dtype=torch.float32), indexing='ij')
        u = (xx + 0.5) * (W / ww) - 0.5
        v = (yy + 0.5) * (H / hh) - 0.5
        fx, fy, cx, cy = [K[:, i].float().view(N, 1, 1) for i in range(4)]
        ray = torch.stack([(u - cx) / fx, (v - cy) / fy, torch.ones_like(u - cx)], -1)
        rb = torch.einsum('nji,nhwj->nhwi', R.float(), ray)                   # direction in camera b (infinite depth): R^T r
        z = rb[..., 2].clamp(min=1e-2)
        ur, vr = rb[..., 0] / z * fx + cx, rb[..., 1] / z * fy + cy
        rotflow = torch.stack([ur - u, vr - v], 1)
        der = fl - rotflow
        return torch.cat([fl / 8, der / 8, ls, pv, torch.ones_like(pv), ray[..., 0].unsqueeze(1), ray[..., 1].unsqueeze(1)], 1)

    def encode_seq(self, img, K, rot=None, rot_avail=None, h_init=None, rot_prev=None, f_prev=None):
        """img [B,T,3,H,W] (0..1), K [B,T,4], rot [B,T-1,3,3] R_{k-1,k} (gyro) or None, rot_avail [B] bool.
        h_init: state after the frame BEFORE img[:,0] (warm start); rot_prev [B,3,3] its rotation to frame 0.
        f_prev: raw pyramid of that previous frame (list of [B,...]) for the flow input of frame 0.
        Returns per frame fused pyramids (list of T lists), states [B,T,S,h,w], last state, raw pyramid of the last frame."""
        B, T = img.shape[:2]
        H, W = img.shape[-2:]
        f = self.base.encode(img.flatten(0, 1))
        f = [x.view(B, T, *x.shape[1:]) for x in f]
        x_all = self.inp(torch.cat([f[2].flatten(0, 1), resize_to(f[3].flatten(0, 1), f[2].shape[-2:])], 1))
        x_all = x_all.view(B, T, *x_all.shape[1:])
        hh, ww = x_all.shape[-2:]
        init = self.h0.expand(B, self.S, hh, ww)
        h = init if h_init is None else h_init
        if rot_avail is None:
            rot_avail = torch.ones(B, dtype=torch.bool, device=img.device) if (rot is not None or rot_prev is not None) else torch.zeros(B, dtype=torch.bool, device=img.device)
        eye = torch.eye(3, device=img.device).expand(B, 3, 3)
        # flow input for every frame with a predecessor (one batched neck call)
        Rs = []
        for k in range(T):
            if k > 0:
                Rs.append(rot[:, k - 1].float() if rot is not None else eye)
            else:
                Rs.append(rot_prev.float() if rot_prev is not None else eye)
        Rs = [torch.where(rot_avail.view(B, 1, 1), R_, eye) for R_ in Rs]
        pa, pb, Kp, Rp = [], [], [], []
        if f_prev is not None:
            pa.append([x for x in f_prev]); pb.append([x[:, 0] for x in f]); Kp.append(K[:, 0]); Rp.append(Rs[0])
        for k in range(1, T):
            pa.append([x[:, k - 1] for x in f]); pb.append([x[:, k] for x in f]); Kp.append(K[:, k]); Rp.append(Rs[k])
        flin = None
        if pa:
            ff = self.flow_feat([torch.cat([q[l] for q in pa], 0) for l in range(4)], [torch.cat([q[l] for q in pb], 0) for l in range(4)],
                                torch.cat(Kp, 0), H, W, torch.cat(Rp, 0), hh, ww)
            flin = list(ff.split(B, 0))
            if f_prev is None:
                flin = [torch.zeros_like(flin[0])] + flin
        hs, fused = [], []
        for k in range(T):
            x = x_all[:, k]
            Rk = None
            if k > 0 and rot is not None:
                Rk = rot[:, k - 1].float()
            elif k == 0 and h_init is not None and rot_prev is not None:
                Rk = rot_prev.float()
            if k > 0 or h_init is not None:
                if Rk is not None:
                    Rk = torch.where(rot_avail.view(B, 1, 1), Rk, eye)
                    h = rot_warp(h, Rk, K[:, k], H, W, init)
                    rv = _so3_log(Rk) * 10.0
                else:
                    rv = torch.zeros(B, 3, device=img.device)
                av = rot_avail.view(B, 1).float() * (1.0 if Rk is not None else 0.0)
                x = x + self.imu(torch.cat([rv * av, av], 1).to(x.dtype)).view(B, self.S, 1, 1)
            if flin is not None:
                x = x + self.flow_in(flin[k].to(x.dtype))
            h = self.gru(x, h.to(x.dtype))
            hs.append(h)
            fk = [f[0][:, k], f[1][:, k] + self.a8(resize_to(h, f[1].shape[-2:])), f[2][:, k] + self.a16(h),
                  f[3][:, k] + self.a32(F.adaptive_avg_pool2d(h, f[3].shape[-2:]))]
            fused.append(fk)
        return fused, torch.stack(hs, 1), h, [x[:, -1] for x in f]

    def motion_head(self, h, K, W=320):
        """h [N,S,h,w] -> dict(dir [N,3], lnspeed [N], ls_dir, ls_sp, grav [N,3], ls_g)"""
        a = torch.softmax(self.att(h).float().flatten(2), -1)
        hf = h.float().flatten(2)
        grid = F.adaptive_avg_pool2d(h.float(), (3, 4)).flatten(1)        # keeps the layout (focus of expansion)
        z = torch.cat([grid, (hf * a).sum(-1), hf.mean(-1), torch.log(K[:, 0:1] * (320.0 / W) / 150.0), K[:, 2:4] / torch.tensor([W, W * 0.75], device=K.device) - 0.5], 1)
        o = self.motion(z.to(self.motion[0].weight.dtype)).float()
        return {'vdir': F.normalize(o[:, 0:3] + torch.tensor([0., 0., 1e-3], device=o.device), dim=1), 'lnspeed': o[:, 3] - 0.7,
                'ls_vdir': o[:, 4].clamp(-6, 3) - 1.0, 'ls_sp': o[:, 5].clamp(-6, 3) - 1.0,
                'grav': F.normalize(o[:, 6:9] + torch.tensor([0., 1., 0.], device=o.device), dim=1), 'ls_g': o[:, 9].clamp(-7, 2) - 3.0}

    def pairs(self, img, K, fused, ks, decode_frame2=False):
        """v3b heads on fused features for pairs (k, k+1), k in ks: batched over B * len(ks). Returns the v3b output dict."""
        B = img.shape[0]
        H, W = img.shape[-2:]
        f1 = [torch.cat([fused[k][l] for k in ks], 0) for l in range(4)]
        f2 = [torch.cat([fused[k + 1][l] for k in ks], 0) for l in range(4)]
        i1 = torch.cat([img[:, k] for k in ks], 0)
        i2 = torch.cat([img[:, k + 1] for k in ks], 0)
        Kp = torch.cat([K[:, k] for k in ks], 0)
        m = self.base
        out = m.dense(f1, Kp, (H, W), (i1 - m.mean) / m.std)
        if decode_frame2:
            out.update({k + '2': v for k, v in m.dense(f2, Kp, (H, W), (i2 - m.mean) / m.std).items()})
        out.update(m.neck(f1, f2, Kp, (H, W), depth=(out['depth_log'], out['depth_logsig'])))
        out['emb_px1'], out['emb_img1'] = m.embed(f1)
        out['emb_px2'], out['emb_img2'] = m.embed(f2)
        out['feats1'], out['feats2'] = f1, f2
        return out

    def single(self, img, K, fused, ks):
        """dense (per-frame) heads only for frames ks"""
        H, W = img.shape[-2:]
        f1 = [torch.cat([fused[k][l] for k in ks], 0) for l in range(4)]
        i1 = torch.cat([img[:, k] for k in ks], 0)
        Kp = torch.cat([K[:, k] for k in ks], 0)
        m = self.base
        return m.dense(f1, Kp, (H, W), (i1 - m.mean) / m.std)


def _so3_log(R):
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    ang = torch.acos(((tr - 1) / 2).clamp(-1 + 1e-7, 1 - 1e-7))
    vee = torch.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1)
    k = torch.where(ang < 1e-3, 0.5 + ang ** 2 / 12, ang / (2 * torch.sin(ang).clamp(min=1e-7)))
    return vee * k.unsqueeze(1)


# ------------------------------------------------------------------------------------------------ structured depth covariance
class CovHead(nn.Module):
    """Structured Gaussian on ln depth (stage 2, reads DETACHED decoder features and the recurrent state, so it never changes the
    mean): ln-depth error at pixels x = s * 1 + B(x) c + e(x),  s ~ N(0, sig_s^2) (frame-level shared scale),
    c ~ N(0, I_k) (k low-rank spatial modes, predicted basis maps B), e(x) ~ N(0, sig(x)^2) independent (relative / local error).
    Sigma = diag(sig^2) + sig_s^2 11^T + B B^T.  Ablation channel: sig_abs(x), an independent per-pixel sigma (diag-only model)."""
    def __init__(self, D, S, k=3, hid=64):
        super().__init__()
        self.k, self.S = k, S
        self.pix = nn.Sequential(nn.Conv2d(D + 4, hid, 3, padding=1), nn.GELU(), nn.Conv2d(hid, hid, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(hid, 2 + k, 1))          # ln sig_rel, ln sig_abs (ablation), basis k
        self.glob = nn.Sequential(nn.Linear(D + 2 * S + 1, 128), nn.GELU(), nn.Linear(128, 1))
        with torch.no_grad():
            self.pix[-1].weight.mul_(0.1); self.pix[-1].bias.zero_()
            self.pix[-1].bias[0] = math.log(0.1); self.pix[-1].bias[1] = math.log(0.3)
            self.glob[-1].weight.mul_(0.1); self.glob[-1].bias.fill_(math.log(0.3))

    def forward(self, dec_feat, h, K, H, W):
        with torch.autocast('cuda', enabled=False):
            return self._fwd(dec_feat, h, K, H, W)

    def _fwd(self, dec_feat, h, K, H, W):
        """dec_feat [N,D,h4,w4] (detached inside), h [N,S,hs,ws] recurrent state of the same frame (or None), K [N,4]
        -> dict ls_rel [N,1,h4,w4], ls_abs, basis [N,k,h4,w4] (ln-depth units), ls_scale [N]"""
        x = dec_feat.detach().float()
        N, _, hh, ww = x.shape
        yy, xx = torch.meshgrid(torch.arange(hh, device=x.device, dtype=torch.float32), torch.arange(ww, device=x.device, dtype=torch.float32), indexing='ij')
        u = (xx + 0.5) * (W / ww) - 0.5
        v = (yy + 0.5) * (H / hh) - 0.5
        fx, fy, cx, cy = [K[:, i].float().view(N, 1, 1) for i in range(4)]
        rx, ry = (u - cx) / fx, (v - cy) / fy
        logf = torch.log(K[:, 0].float() * (320.0 / W) / 250.0)
        aux = torch.stack([rx, ry, (xx / ww - 0.5).expand(N, -1, -1), (yy / hh - 0.5).expand(N, -1, -1)], 1)
        p = self.pix(torch.cat([x, aux], 1))
        if h is None:
            hm = torch.zeros(N, 2 * self.S, device=x.device)
        else:
            hf = h.detach().float()
            hm = torch.cat([hf.mean((2, 3)), hf.flatten(2).std(2)], 1)
        g = self.glob(torch.cat([x.mean((2, 3)), hm, logf.view(N, 1)], 1)).squeeze(1)
        return {'ls_rel': p[:, 0:1].clamp(-5, 2), 'ls_abs': p[:, 1:2].clamp(-5, 2), 'basis': p[:, 2:], 'ls_scale': g.clamp(-5, 2)}


def structured_nll(r, valid, ls_rel, ls_scale, basis, wgt=None):
    with torch.autocast('cuda', enabled=False):
        return _structured_nll(r.float(), valid, ls_rel.float(), None if ls_scale is None else ls_scale.float(),
                               None if basis is None else basis.float(), None if wgt is None else wgt.float())


def _structured_nll(r, valid, ls_rel, ls_scale, basis, wgt=None):
    """exact Gaussian NLL per point of residuals r [N,n] (label - mean, ln depth) under Sigma = diag(sig^2 / wgt) + sig_s^2 11^T + B B^T
    via Woodbury / matrix determinant lemma. valid [N,n] bool, ls_rel [N,n], ls_scale [N] (or None: no scale term), basis [N,n,k]
    (or None). wgt [N,n] label weights in (0,1] inflate the diagonal. Returns (nll per point [N], mahalanobis/n [N], n [N])."""
    v = valid.float()
    d = torch.exp(2 * ls_rel) + 1e-4
    if wgt is not None:
        d = d / wgt.clamp(min=0.05)
    dinv = v / d
    cols = []
    if ls_scale is not None:
        cols.append(torch.exp(ls_scale).view(-1, 1, 1).expand(-1, r.shape[1], 1))
    if basis is not None:
        cols.append(basis)
    rr = r * v
    quad = (rr * rr * dinv).sum(1)
    logdet = (torch.log(d) * v).sum(1)
    if cols:
        U = torch.cat(cols, 2) * v.unsqueeze(2)                         # N,n,m
        m = U.shape[2]
        A = torch.eye(m, device=r.device).unsqueeze(0) + torch.einsum('nim,ni,nil->nml', U, dinv, U)
        b = torch.einsum('nim,ni->nm', U, dinv * rr)
        Lc = torch.linalg.cholesky(A)
        y = torch.cholesky_solve(b.unsqueeze(2), Lc).squeeze(2)
        quad = quad - (b * y).sum(1)
        logdet = logdet + 2 * torch.log(torch.diagonal(Lc, dim1=1, dim2=2)).sum(1)
    n = v.sum(1).clamp(min=1)
    nll = 0.5 * (quad + logdet) / n + 0.5 * math.log(2 * math.pi)
    return nll, quad / n, n
