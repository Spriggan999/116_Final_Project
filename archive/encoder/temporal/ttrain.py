"""Train the temporal teacher (owner: enctemporal).

    source tools/env.sh; cd enc; flock gpu.lock $PY temporal/ttrain.py --name teacher-t-v1 [--steps 9000] [--max-minutes 45]
Resumable (ckpt/<name>/last.pt every few minutes; exit 3 = turn ended, 0 = done). Logs to W&B (vio-encoder, group teacher).

Steps alternate: 2 x clip batch (5-frame dense-label clips of the main TRAIN split, gap 1) and 1 x feed batch (16-frame windows
of training-type long flights: rooms train-hard/-med, s4 warehouse/forest, the three real-train flights; domain balanced).
Losses
  clip:  v3b multi-task losses (compute_losses, v3b learned task weights) on pairs (k, k+1) read from the STATEFUL features;
         temporal scale consistency (within-clip sd of the per-frame metric-depth bias); cross-frame depth consistency
         (frame-k depth moved by the GT pose vs frame-(k+1) depth at the GT flow target); motion head (velocity direction,
         ln speed, gravity, Laplace NLL with predicted sigma); invariance (VICReg) between the clip and a photometrically
         perturbed copy (blur 0-50 ms along the GT flow, exposure x0.5-2, sensor noise) on the states and the fused f16.
  feed:  6-frame burn-in without gradient (state warm start), then 10 frames with gradient: motion head (GT pose velocity,
         IMU gravity); pose head via compute_losses (pose only); metric depth vs depth TRIANGULATED from the frozen v3b flow
         (pairs k, k+4) and the GT pose (Laplace NLL with the depth sigma, parallax-weighted) + within-window scale sd;
         sim/real alignment of pooled-state statistics (mean, ln std).
Gyro conditioning: clips GT relative rotation + noise (0.15 deg/frame) + per-clip bias; feeds integrated IMU gyro; dropped p 0.2.
"""
import argparse, math, os, sys, time, json
ENC = '/var/tmp/realism-94445/enc'
sys.path.insert(0, ENC); sys.path.insert(0, ENC + '/temporal')
os.environ.setdefault('WANDB_DIR', ENC + '/wandb')
import lib  # noqa
import numpy as np
import torch
import torch.nn.functional as F
from eval import load_model
from lib.losses import MultiTaskLoss, compute_losses, so3_exp, so3_log
from lib.model import ray_map
from lib.config import to_plain, to_ad
import tdata
from tmodel import TemporalTeacher
from embed_eval import motion_blur, _lin, _srgb

DEV = 'cuda'
H, W = 240, 320
SKY = None


# ------------------------------------------------------------------------------------------------------------- helpers
def rand_rot(n, sig_rad, gen):
    return so3_exp(torch.randn(n, 3, device=DEV, generator=gen) * sig_rad)


def clip_pair_batch(c, ks, cfg):
    """internal pair batch (lib/synth.py names) for pairs (k, k+1), k in ks, flattened k-major"""
    B = c['img'].shape[0]
    cat = lambda x: torch.cat([x[:, k] for k in ks], 0)
    T = cat(c['T_k1_k']).float()
    R10, t10 = T[:, :3, :3], T[:, :3, 3]
    depth = cat(c['depth']).float()
    sem = cat(c['sem']).long()
    depth = torch.where((sem == cfg.data.sky_id).unsqueeze(1), torch.zeros_like(depth), depth)
    av = c['avail'].bool().repeat(len(ks), 1)
    names = ['depth', 'normals', 'flow', 'fstat', 'sem', 'inst', 'pose', 'gravity', 'metric']
    a = {n: av[:, i] for i, n in enumerate(names)}
    return {'img1': cat(c['img']), 'img2': torch.cat([c['img'][:, k + 1] for k in ks], 0), 'K': cat(c['K']).float(),
            'R': R10.transpose(1, 2), 't': -torch.einsum('bji,bj->bi', R10, t10), 'depth': depth,
            'normals': cat(c['normals']).float() * cat(c['normals_valid']).unsqueeze(1), 'flow': cat(c['flow']).float(),
            'status': cat(c['fstat']).long(), 'sem': sem, 'inst': torch.zeros_like(sem), 'gravity': cat(c['gravity']).float(),
            'domain': c['domain'].repeat(len(ks)), 'heldout': torch.zeros(B * len(ks), dtype=torch.bool, device=DEV),
            'gap': torch.ones(B * len(ks), device=DEV), 'grey': c['grey'].repeat(len(ks)),
            'avail': {'depth': a['depth'], 'normals': a['normals'], 'flow': a['flow'], 'status': a['fstat'], 'sem': a['sem'],
                      'inst': torch.zeros_like(a['inst']), 'pose': a['pose'], 'gravity': a['gravity'], 'metric': a['metric']}}


def pose_only_batch(img, K, P, ks):
    """feed pair batch with pose labels only. P [B,L,4,4] = T_cs_ck"""
    B = img.shape[0]
    cat = lambda x: torch.cat([x[:, k] for k in ks], 0)
    P1, P2 = cat(P), torch.cat([P[:, k + 1] for k in ks], 0)
    R = P1[:, :3, :3].transpose(1, 2) @ P2[:, :3, :3]
    t = torch.einsum('bji,bj->bi', P1[:, :3, :3], P2[:, :3, 3] - P1[:, :3, 3])
    N = B * len(ks)
    z = torch.zeros(N, dtype=torch.bool, device=DEV)
    zi = torch.zeros(N, H, W, dtype=torch.long, device=DEV)
    return {'img1': cat(img), 'img2': torch.cat([img[:, k + 1] for k in ks], 0), 'K': cat(K), 'R': R, 't': t,
            'depth': torch.zeros(N, 1, H, W, device=DEV), 'normals': torch.zeros(N, 3, H, W, device=DEV),
            'flow': torch.zeros(N, 2, H, W, device=DEV), 'status': zi + 255, 'sem': zi + 255, 'inst': zi,
            'gravity': torch.zeros(N, 3, device=DEV), 'domain': torch.zeros(N, dtype=torch.long, device=DEV), 'heldout': z,
            'gap': torch.ones(N, device=DEV), 'grey': torch.ones(N, dtype=torch.long, device=DEV),
            'avail': {k: (~z if k == 'pose' else z) for k in ('depth', 'normals', 'flow', 'status', 'sem', 'inst', 'pose', 'gravity', 'metric')}}


def velocities(Pc, dt):
    """Pc [B,T,4,4] poses T_c0_ck (any common frame); dt [B,T-1] -> camera-frame velocity at each frame [B,T,3]
    (central difference, one-sided at the ends)"""
    B, T = Pc.shape[:2]
    p, R = Pc[:, :, :3, 3], Pc[:, :, :3, :3]
    v = []
    for k in range(T):
        a, b = max(0, k - 1), min(T - 1, k + 1)
        tt = dt[:, a:b].sum(1).clamp(min=1e-3)
        v.append(torch.einsum('bji,bj->bi', R[:, k], p[:, b] - p[:, a]) / tt.unsqueeze(1))
    return torch.stack(v, 1)


def chain_poses(Tk1k):
    """[B,T-1,4,4] X_{k+1} = T X_k -> P [B,T,4,4] = T_c0_ck"""
    B, n = Tk1k.shape[:2]
    P = [torch.eye(4, device=DEV).expand(B, 4, 4)]
    for k in range(n):
        P.append(P[-1] @ torch.linalg.inv(Tk1k[:, k].float()))
    return torch.stack(P, 1)


def motion_loss(mo, v, grav, mg, wk):
    """mo: motion head outputs over N frames; v [N,3]; grav [N,3]; mg [N] gravity valid; wk [N] frame weight"""
    sp = v.norm(dim=1)
    vd = v / sp.clamp(min=1e-6).unsqueeze(1)
    md = (sp > 0.1).float() * wk
    ms = (sp > 0.05).float() * wk
    # means trained with plain L1 (full gradient regardless of the predicted sigma); sigmas with a Laplace NLL on the DETACHED error
    ch = (mo['vdir'] - vd).norm(dim=1)
    nll = lambda e, ls: e.detach() * torch.exp(-ls) + ls
    l_d = 2 * ch + 0.5 * nll(ch, mo['ls_vdir'])
    es = (mo['lnspeed'] - torch.log(sp.clamp(min=1e-3))).abs()
    l_s = es + 0.5 * nll(es, mo['ls_sp'])
    eg = torch.acos((mo['grav'] * grav).sum(1).clamp(-1 + 1e-6, 1 - 1e-6))
    l_g = 4 * eg + 0.5 * nll(eg, mo['ls_g'])
    mgw = mg.float() * wk
    L = (l_d * md).sum() / md.sum().clamp(min=1) + (l_s * ms).sum() / ms.sum().clamp(min=1) + 0.5 * (l_g * mgw).sum() / mgw.sum().clamp(min=1)
    stats = {'mot_vdir_deg': (torch.rad2deg(2 * torch.asin((ch / 2).clamp(max=1))) * md).sum() / md.sum().clamp(min=1),
             'mot_sp_ln': (es * ms).sum() / ms.sum().clamp(min=1), 'mot_grav_deg': torch.rad2deg((eg * mgw).sum() / mgw.sum().clamp(min=1))}
    return L, {k: v_.detach() for k, v_ in stats.items()}


def per_image_bias(pred_log, gt_log, m):
    n = m.flatten(1).sum(1)
    b = (torch.where(m, pred_log - gt_log, torch.zeros_like(pred_log))).flatten(1).sum(1) / n.clamp(min=1)
    return b, n > 50


def vicreg(a, b):
    """a, b [N,C] -> invariance, variance, covariance terms"""
    inv = F.mse_loss(a, b)
    l_var, l_cov = 0.0, 0.0
    for x in (a, b):
        x = x - x.mean(0)
        std = torch.sqrt(x.var(0) + 1e-4)
        l_var = l_var + F.relu(1 - std).mean()
        cv = (x.T @ x) / (x.shape[0] - 1)
        off = cv - torch.diag(torch.diag(cv))
        l_cov = l_cov + (off ** 2).sum() / x.shape[1]
    return inv, l_var / 2, l_cov / 2


def gpu_perturb(img, flow, dt, gen):
    """img [B,T,3,H,W]; flow [B,T-1,2,H,W] (px per frame) -> perturbed copy: motion blur 0-50 ms along the flow (same field for all
    frames of a clip from the nearest pair), exposure x0.5-2, shot + read noise, 8-bit"""
    B, T = img.shape[:2]
    out = img.clone()
    e = torch.rand(B, generator=gen, device=DEV) * 0.05
    gain = torch.exp((torch.rand(B, generator=gen, device=DEV) * 2 - 1) * math.log(2.0))
    well = 800 + torch.rand(B, generator=gen, device=DEV) * 8000
    for k in range(T):
        f = flow[:, min(k, T - 2)] * (e / dt).clamp(max=1.0).view(B, 1, 1, 1)
        x = motion_blur(img[:, k].float(), f)
        l = _lin(x) * gain.view(B, 1, 1, 1)
        s = torch.sqrt(l.clamp(0, 1) / well.view(B, 1, 1, 1) + 0.01 ** 2)
        out[:, k] = _srgb(l + s * torch.randn(l.shape, generator=gen, device=DEV))
    return out


def triangulate(flow, K, R, t):
    """flow [N,2,H,W] frame a -> b (px); K [N,4]; R, t: pose of camera b in camera a (X_a = R X_b + t).
    -> z-depth in camera a [N,1,H,W], parallax angle (deg) [N,1,H,W]"""
    N = flow.shape[0]
    yy, xx = torch.meshgrid(torch.arange(H, device=DEV, dtype=torch.float32), torch.arange(W, device=DEV, dtype=torch.float32), indexing='ij')
    fx, fy, cx, cy = [K[:, i].view(N, 1, 1) for i in range(4)]
    a = torch.stack([(xx - cx) / fx, (yy - cy) / fy, torch.ones(N, H, W, device=DEV)], -1)
    u2, v2 = xx + flow[:, 0], yy + flow[:, 1]
    b = torch.stack([(u2 - cx) / fx, (v2 - cy) / fy, torch.ones(N, H, W, device=DEV)], -1)
    rb = torch.einsum('nij,nhwj->nhwi', R, b)
    # least squares d1 a - d2 rb = t
    aa = (a * a).sum(-1); bb = (rb * rb).sum(-1); ab = (a * rb).sum(-1)
    at = (a * t.view(N, 1, 1, 3)).sum(-1); bt = (rb * t.view(N, 1, 1, 3)).sum(-1)
    det = aa * bb - ab * ab
    d1 = (bb * at - ab * bt) / det.clamp(min=1e-12)
    d2 = (ab * at - aa * bt) / det.clamp(min=1e-12)
    cosp = ab / torch.sqrt(aa * bb)
    par = torch.rad2deg(torch.acos(cosp.clamp(-1, 1)))
    ok = (d1 > 0.1) & (d2 > 0.1) & (d1 < 100) & (det > 1e-10)
    return torch.where(ok, d1, torch.zeros_like(d1)).unsqueeze(1), torch.where(ok, par, torch.zeros_like(par)).unsqueeze(1)



def corner_points(img, valid, n, gen):
    """sample n tracked-corner-like pixels per image among valid ones: P ~ sqrt(Shi-Tomasi lambda_min) (+ small floor).
    img [N,3,H,W] 0..1, valid [N,1,H,W] bool -> idx [N,n] (flat), ok [N,n] bool"""
    g = img.float().mean(1, keepdim=True)
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=img.device, dtype=torch.float32).view(1, 1, 3, 3) / 8
    gx, gy = F.conv2d(g, kx, padding=1), F.conv2d(g, kx.transpose(2, 3), padding=1)
    box = lambda x: F.avg_pool2d(x, 5, 1, 2)
    a, b_, c = box(gx * gx), box(gx * gy), box(gy * gy)
    lmin = 0.5 * (a + c - torch.sqrt((a - c) ** 2 + 4 * b_ * b_ + 1e-12))
    w = (lmin.clamp(min=0).sqrt() + 1e-4) * valid.float()
    w = w.flatten(1)
    u = torch.rand(w.shape, generator=gen, device=w.device).clamp(1e-9, 1)
    key = torch.where(w > 0, torch.log(u) / w, torch.full_like(w, -1e30))        # weighted sampling w/o replacement (A-Res)
    idx = key.topk(n, 1).indices
    ok = torch.gather(w, 1, idx) > 0
    return idx, ok


def gather_px(x, idx, H, W):
    """x [N,C,h,w] (any stride) at flat full-res pixel indices idx [N,n] (bilinear) -> [N,n,C]"""
    yy, xx = (idx // W).float(), (idx % W).float()
    h, w = x.shape[-2:]
    gx_ = ((xx + 0.5) / W) * 2 - 1
    gy_ = ((yy + 0.5) / H) * 2 - 1
    grid = torch.stack([gx_, gy_], -1).unsqueeze(1)                          # N,1,n,2
    return F.grid_sample(x.float(), grid, align_corners=False).squeeze(2).transpose(1, 2)


def cov_loss(model, out, hk, img, K, lab_log, valid, gen, n=256, wgt=None):
    """structured-Gaussian NLL (and the per-pixel-only ablation) at corner-like points. lab_log/valid/wgt [N,1,H,W] full res;
    out: v3b dense outputs (depth_log, dec_feat) of the same frames; hk [N,S,hs,ws] state of these frames."""
    H, W = img.shape[-2:]
    co = model.cov(out['dec_feat'], hk, K, H, W)
    idx, ok = corner_points(img, valid, n, gen)
    mu = torch.gather(out['depth_log'].float().detach().flatten(1), 1, idx)
    lab = torch.gather(lab_log.float().flatten(1), 1, idx)
    r = lab - mu
    ok = ok & (r.abs() < 2.5) & torch.isfinite(r)
    r = torch.where(ok, r, torch.zeros_like(r))
    wg = torch.gather(wgt.float().flatten(1), 1, idx) if wgt is not None else None
    lr_ = gather_px(co['ls_rel'], idx, H, W)[..., 0]
    la_ = gather_px(co['ls_abs'], idx, H, W)[..., 0]
    bs_ = gather_px(co['basis'], idx, H, W)
    good = ok.sum(1) >= 32
    if not good.any():
        z = co['ls_scale'].sum() * 0
        return z, {}
    from tmodel import structured_nll
    sel = lambda t: t[good]
    nll_s, q_s, nn_ = structured_nll(sel(r), sel(ok), sel(lr_), sel(co['ls_scale']), sel(bs_), sel(wg) if wg is not None else None)
    nll_d, q_d, _ = structured_nll(sel(r), sel(ok), sel(la_), None, None, sel(wg) if wg is not None else None)
    rg, okg = sel(r), sel(ok)
    med = torch.stack([rr[o].median() for rr, o in zip(rg, okg)])
    terms = {'cov_nll': nll_s.mean().detach(), 'cov_nll_diag': nll_d.mean().detach(), 'cov_maha': q_s.mean().detach(),
             'cov_sig_scale': torch.exp(co['ls_scale']).mean().detach(), 'cov_scale_z2': ((med / torch.exp(sel(co['ls_scale']))) ** 2).mean().detach()}
    return nll_s.mean() + nll_d.mean(), terms

# ------------------------------------------------------------------------------------------------------------- steps
def clip_step(model, crit, cfg, c, gen, A):
    B, T = c['img'].shape[:2]
    ks = list(range(T - 1))
    Pc = chain_poses(c['T_k1_k'])
    rot = (Pc[:, :-1, :3, :3].transpose(-1, -2) @ Pc[:, 1:, :3, :3])                       # R_{k,k+1}
    noise = rand_rot(B * (T - 1), math.radians(0.15), gen).view(B, T - 1, 3, 3)
    bias = rand_rot(B, math.radians(0.05), gen).unsqueeze(1)
    rot = rot @ noise @ bias
    ravail = (torch.rand(B, generator=gen, device=DEV) > 0.2) & c['avail'][:, 6].bool()
    fused, hs, _, _ = model.encode_seq(c['img'], c['K'], rot, ravail)
    pb = clip_pair_batch(c, ks, cfg)
    if A.clip_max_depth > 0:            # far field (MidAir horizon terrain) is irrelevant for tracked corners and dominates the scale bias
        pb['depth'] = torch.where(pb['depth'] > A.clip_max_depth, torch.zeros_like(pb['depth']), pb['depth'])
    out = model.pairs(c['img'], c['K'], fused, ks)
    total, terms = compute_losses(pb, out, cfg, crit)
    terms = {k: v for k, v in terms.items() if not k.startswith('w/')}
    # temporal scale consistency of metric depth across the clip
    vm = (pb['depth'] > 0) & pb['avail']['metric'].view(-1, 1, 1, 1) & pb['avail']['depth'].view(-1, 1, 1, 1)
    gl = torch.log(pb['depth'].clamp(min=1e-3))
    b, ok = per_image_bias(out['depth_log'].float(), gl, vm)
    b, ok = b.view(T - 1, B), ok.view(T - 1, B)
    okc = ok.all(0)
    l_sc = (b - b.mean(0, keepdim=True)).abs().mean(0)[okc].mean() if okc.any() else total * 0
    # cross-frame depth consistency: frame k depth moved by the GT pose vs frame k+1 depth at the GT flow target
    dl = out['depth_log'].float().view(T - 1, B, 1, H, W)
    l_x, nx = 0.0, 0
    for k in range(T - 2):
        Kk = c['K'][:, k].float()
        ray = ray_map(Kk, H, W, H, W)
        Xk = ray / ray[:, 2:3] * torch.exp(dl[k])
        Tk = c['T_k1_k'][:, k].float()
        X1 = torch.einsum('bij,bjhw->bihw', Tk[:, :3, :3], Xk) + Tk[:, :3, 3].view(B, 3, 1, 1)
        fl = c['flow'][:, k].float()
        yy, xx = torch.meshgrid(torch.arange(H, device=DEV, dtype=torch.float32), torch.arange(W, device=DEV, dtype=torch.float32), indexing='ij')
        g = torch.stack([(xx + fl[:, 0]) / (W - 1) * 2 - 1, (yy + fl[:, 1]) / (H - 1) * 2 - 1], -1)
        d1s = F.grid_sample(dl[k + 1], g, mode='bilinear', align_corners=True)
        m = (c['fstat'][:, k] == 0).unsqueeze(1) & (X1[:, 2:3] > 0.05) & c['avail'][:, 2].bool().view(B, 1, 1, 1) & (c['depth'][:, k] > 0)
        if A.clip_max_depth > 0:
            m = m & (c['depth'][:, k] < A.clip_max_depth)
        if m.any():
            r = (torch.log(X1[:, 2:3].clamp(min=0.05)) - d1s).abs()
            l_x = l_x + r[m].mean(); nx += 1
    l_x = l_x / max(nx, 1)
    # motion head on all frames (frame 0 has no history: weight 0.3)
    v = velocities(Pc, c['dt'].float().view(B, 1).expand(B, T - 1))
    N = B * T
    mo = model.motion_head(hs.flatten(0, 1), c['K'].flatten(0, 1).float())
    wk = torch.tensor([0.3] + [1.0] * (T - 1), device=DEV).repeat(B)
    mpose = c['avail'][:, 6].bool().view(B, 1).expand(B, T).flatten()
    mg = c['avail'][:, 7].bool().view(B, 1).expand(B, T).flatten()
    l_m, mst = motion_loss(mo, v.flatten(0, 1), c['gravity'].flatten(0, 1).float(), mg, wk * mpose.float())
    # invariance under photometric perturbation (states + fused f16, pooled 2x)
    l_inv = total * 0
    if A.w_inv > 0:
        imgB = gpu_perturb(c['img'], c['flow'].float(), c['dt'].float(), gen)
        fusedB, hsB, _, _ = model.encode_seq(imgB, c['K'], rot, ravail)
        pa = F.avg_pool2d(hs.flatten(0, 1).float(), 2).permute(0, 2, 3, 1).reshape(-1, model.S)
        pbb = F.avg_pool2d(hsB.flatten(0, 1).float(), 2).permute(0, 2, 3, 1).reshape(-1, model.S)
        inv, var, cov = vicreg(pa, pbb)
        fa = torch.stack([F.adaptive_avg_pool2d(f[2].float(), (4, 5)) for f in fused], 1).flatten(0, 1)
        fb = torch.stack([F.adaptive_avg_pool2d(f[2].float(), (4, 5)) for f in fusedB], 1).flatten(0, 1)
        inv_f = F.mse_loss(fa, fb) / fa.var().clamp(min=1e-4)
        moB = model.motion_head(hsB.flatten(0, 1), c['K'].flatten(0, 1).float())
        l_mB, _ = motion_loss(moB, v.flatten(0, 1), c['gravity'].flatten(0, 1).float(), mg, wk * mpose.float())
        l_inv = 25 * inv + 25 * var + cov + inv_f + 0.5 * l_mB
        terms.update({'inv_state': inv.detach(), 'var_state': var.detach() if torch.is_tensor(var) else var, 'cov_state': cov.detach(),
                      'inv_f16': inv_f.detach()})
    loss = total + A.w_sc * l_sc + A.w_x * l_x + A.w_mot * l_m + A.w_inv * 0.04 * l_inv
    if getattr(model, 'cov', None) is not None and A.w_cov > 0:
        i1 = torch.cat([c['img'][:, k] for k in ks], 0)
        hk = torch.cat([hs[:, k] for k in ks], 0)
        Kp = torch.cat([c['K'][:, k] for k in ks], 0)
        l_cv, tcv = cov_loss(model, out, hk, i1, Kp, gl, vm, gen, A.cov_pts)
        loss = loss + A.w_cov * l_cv
        terms.update(tcv)
    terms.update({'task_total': total.detach(), 'scale_sd': l_sc.detach(), 'xframe': l_x.detach() if torch.is_tensor(l_x) else torch.tensor(l_x),
                  'motion': l_m.detach(), **mst})
    return loss, terms


def feed_step(model, crit, cfg, f, teacher, gen, A):
    img, K, P, gyro, grav, dt = f['img'], f['K'].float(), f['pose'].float(), f['gyro'].float(), f['gravity'].float(), f['dt'].float()
    B, L = img.shape[:2]
    nb = A.burn
    ravail = torch.rand(B, generator=gen, device=DEV) > 0.2
    with torch.no_grad():
        _, _, hb, fb = model.encode_seq(img[:, :nb], K[:, :nb], gyro[:, :nb - 1], ravail)
    # continue: state before frame nb is hb (after frame nb-1); warp with gyro[nb-1] inside encode_seq via h_init + rot_prev
    rot = gyro[:, nb - 1:]
    fused, hs, _, _ = model.encode_seq(img[:, nb:], K[:, nb:], rot[:, 1:], ravail, h_init=hb, rot_prev=rot[:, 0], f_prev=fb)
    Lg = L - nb
    Pg = P[:, nb:]
    # motion
    v = velocities(Pg, dt[:, nb:])
    mo = model.motion_head(hs.flatten(0, 1), K[:, nb:].flatten(0, 1))
    one = torch.ones(B * Lg, device=DEV)
    l_m, mst = motion_loss(mo, v.flatten(0, 1), grav[:, nb:].flatten(0, 1), one.bool(), one)
    # pose head + depth vs triangulation on pairs (k, k+1) with k such that k+4 < Lg
    ks = list(range(0, Lg - 4, 2))
    pb = pose_only_batch(img[:, nb:], K[:, nb:], Pg, ks)
    out = model.pairs(img[:, nb:], K[:, nb:], fused, ks)
    total, terms = compute_losses(pb, out, cfg, crit)
    terms = {('feed_' + k): v_ for k, v_ in terms.items() if not k.startswith('w/') and k.startswith('pose')}
    with torch.no_grad():
        i1 = torch.cat([img[:, nb + k] for k in ks], 0); i4 = torch.cat([img[:, nb + k + 4] for k in ks], 0)
        Kp = torch.cat([K[:, nb + k] for k in ks], 0)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            to = teacher(i1, i4, Kp, decode_frame2=False)
        P1 = torch.cat([Pg[:, k] for k in ks], 0); P4 = torch.cat([Pg[:, k + 4] for k in ks], 0)
        R = P1[:, :3, :3].transpose(1, 2) @ P4[:, :3, :3]
        t = torch.einsum('bji,bj->bi', P1[:, :3, :3], P4[:, :3, 3] - P1[:, :3, 3])
        z, par = triangulate(to['flow'].float(), Kp, R, t)
        pv = torch.softmax(to['status'].float(), 1)[:, 0:1]
        fs = torch.exp(to['flow_logsig'].float())
        wgt = (par / 3.0).clamp(max=1.0) * (pv > 0.7).float() * (fs < 0.6).float() * (par > 1.0).float() * (z > 0).float()
    dlp, dls = out['depth_log'].float(), out['depth_logsig'].float()
    lz = torch.log(z.clamp(min=0.1))
    e = (dlp - lz).abs()
    # mean: plain L1 (the sigma cannot absorb the error); sigma: Laplace NLL on the detached error
    nll = ((2 * e + 0.5 * (e.detach() * torch.exp(-dls) + dls)) * wgt).sum() / wgt.sum().clamp(min=1)
    m = wgt > 0.3
    b, ok = per_image_bias(dlp, lz, m)
    b, ok = b.view(len(ks), B), ok.view(len(ks), B)
    okc = ok.sum(0) >= 2
    l_sc = ((b - (b * ok).sum(0, keepdim=True) / ok.sum(0, keepdim=True).clamp(min=1)).abs() * ok).sum(0)[okc].mean() if okc.any() else nll * 0
    # state-length consistency (v2a): the depth scale must not depend on how long the state has run. Target: the same frame
    # encoded with a SHORT state (its 4 previous frames only, as in the 5-frame clips that carry dense GT), detached.
    l_len = nll * 0
    if A.w_len > 0:
        kl = ks[-1]; j = nb + kl
        with torch.no_grad():
            fs_, _, _, _ = model.encode_seq(img[:, j - 4:j + 1], K[:, j - 4:j + 1], gyro[:, j - 4:j], ravail)
            ds_ = model.single(img[:, j - 4:j + 1], K[:, j - 4:j + 1], fs_, [4])['depth_log'].float()
        dl_long = out['depth_log'].float()[-B:]
        l_len = (dl_long - ds_).mean((1, 2, 3)).abs().mean()
    # sim/real alignment of pooled state statistics
    l_al = nll * 0
    real = f['domain'] == 3
    if real.any() and (~real).any():
        pooled = hs.float().mean((3, 4))                    # B,Lg,S
        a_, s_ = pooled[real].flatten(0, 1), pooled[~real].flatten(0, 1)
        l_al = (a_.mean(0) - s_.mean(0)).pow(2).mean() + (torch.log(a_.std(0) + 1e-3) - torch.log(s_.std(0) + 1e-3)).pow(2).mean()
    loss = A.w_feed_task * total + A.w_mot * l_m + A.w_tri * nll + A.w_sc * l_sc + A.w_align * l_al + A.w_len * l_len
    tcv = {}
    if getattr(model, 'cov', None) is not None and A.w_cov > 0:
        ig = torch.cat([img[:, nb + k] for k in ks], 0)
        hk = torch.cat([hs[:, k] for k in ks], 0)
        l_cv, tcv = cov_loss(model, out, hk, ig, Kp, lz, wgt > 0.3, gen, A.cov_pts, wgt=wgt)
        loss = loss + A.w_cov * l_cv
        tcv = {('feed_' + k): v_ for k, v_ in tcv.items()}
    terms.update({'feed_task': total.detach(), 'feed_tri_nll': nll.detach(), 'feed_tri_bias_abs': (b.abs() * ok).sum() / ok.sum().clamp(min=1),
                  'feed_scale_sd': l_sc.detach(), 'feed_len': l_len.detach(), 'feed_align': l_al.detach(), 'feed_tri_cover': (wgt > 0.3).float().mean(),
                  **{('feed_' + k): v_ for k, v_ in mst.items()}, **tcv})
    return loss, terms


# ------------------------------------------------------------------------------------------------------------- validation
MIDAIR_IDX = -1          # set in main from the index's source list
@torch.no_grad()
def validate(model, cfg, crit, vl, n_batches=25):
    model.eval()
    acc = {}
    for i, c in enumerate(vl):
        if i >= n_batches:
            break
        c = {k: (v.to(DEV, non_blocking=True) if torch.is_tensor(v) else v) for k, v in c.items()}
        c['img'] = c['img'].float()
        B, T = c['img'].shape[:2]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            Pc = chain_poses(c['T_k1_k'])
            rot = Pc[:, :-1, :3, :3].transpose(-1, -2) @ Pc[:, 1:, :3, :3]
            fused, hs, _, _ = model.encode_seq(c['img'], c['K'].float(), rot, c['avail'][:, 6].bool())
            ks = list(range(T - 1))
            out = model.pairs(c['img'], c['K'].float(), fused, ks)
            mo = model.motion_head(hs.flatten(0, 1), c['K'].flatten(0, 1).float())
        pb = clip_pair_batch(c, ks, cfg)
        vm = (pb['depth'] > 0) & pb['avail']['metric'].view(-1, 1, 1, 1)
        b, ok = per_image_bias(out['depth_log'].float(), torch.log(pb['depth'].clamp(min=1e-3)), vm)
        b, ok = b.view(T - 1, B), ok.view(T - 1, B)
        okc = ok.all(0)
        fv = (pb['status'] == 0) & pb['avail']['flow'].view(-1, 1, 1)
        epe = (out['flow'].float() - pb['flow']).norm(dim=1)[fv].mean()
        v = velocities(Pc, c['dt'].float().view(B, 1).expand(B, T - 1)).flatten(0, 1)
        mg = c['avail'][:, 7].bool().view(B, 1).expand(B, T).flatten()
        wk = torch.tensor([0.0] + [1.0] * (T - 1), device=DEV).repeat(B)
        _, mst = motion_loss(mo, v, c['gravity'].flatten(0, 1).float(), mg, wk)
        if getattr(model, 'cov', None) is not None:
            vmv = vm & pb['avail']['depth'].view(-1, 1, 1, 1)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                hk = torch.cat([hs[:, k] for k in ks], 0)
                i1 = torch.cat([c['img'][:, k] for k in ks], 0)
                Kp = torch.cat([c['K'][:, k] for k in ks], 0).float()
                _, tcv = cov_loss(model, out, hk, i1, Kp, torch.log(pb['depth'].clamp(min=1e-3)), vmv,
                                  torch.Generator(device=DEV).manual_seed(i), 256)
            for k_, v_ in tcv.items():
                acc.setdefault(k_, []).append(float(v_))
        dom = c['domain'].view(1, B).expand(T - 1, B)
        src = c['source'].to(dom.device).view(1, B).expand(T - 1, B)
        for di, dn in enumerate(['room', 'warehouse', 'forest']):
            mm_ = ok & (dom == di)
            if dn == 'forest':
                mid = ok & (src == MIDAIR_IDX)
                if mid.any():
                    vm80 = vm & (pb['depth'] < 80.0)
                    b80, ok80 = per_image_bias(out['depth_log'].float(), torch.log(pb['depth'].clamp(min=1e-3)), vm80)
                    b80, ok80 = b80.view(T - 1, B), ok80.view(T - 1, B)
                    m80 = mid & ok80
                    if m80.any():
                        acc.setdefault('abs_bias_midair_lt80', []).append(float(b80[m80].abs().mean()))
                        acc.setdefault('bias_midair_lt80', []).append(float(b80[m80].mean()))
                    acc.setdefault('abs_bias_midair', []).append(float(b[mid].abs().mean()))
                    acc.setdefault('bias_midair', []).append(float(b[mid].mean()))
                fo = mm_ & (src != MIDAIR_IDX)
                if fo.any():
                    acc.setdefault('abs_bias_forest_nomidair', []).append(float(b[fo].abs().mean()))
                    acc.setdefault('bias_forest_nomidair', []).append(float(b[fo].mean()))
            if mm_.any():
                acc.setdefault(f'abs_bias_{dn}', []).append(float(b[mm_].abs().mean()))
                acc.setdefault(f'bias_{dn}', []).append(float(b[mm_].mean()))
        r = {'abs_bias': b[ok].abs().mean(), 'clip_scale_sd': b[:, okc].std(0).mean() if okc.any() else torch.tensor(float('nan')),
             'flow_epe': epe, **mst}
        for k, v_ in r.items():
            acc.setdefault(k, []).append(float(v_))
    model.train()
    res = {k: float(np.nanmean(v)) for k, v in acc.items()}
    res['score'] = res['abs_bias'] + 2 * res['clip_scale_sd'] + res['mot_sp_ln'] + res['mot_vdir_deg'] / 20 + res['flow_epe'] / 4
    if 'cov_nll' in res:
        res['score'] += 0.5 * res['cov_nll']
    return res


# ------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='teacher-t-v1')
    ap.add_argument('--init', default=ENC + '/ckpt/teacher-s-v3b/best.pt')
    ap.add_argument('--steps', type=int, default=9000)
    ap.add_argument('--clip-bs', type=int, default=6)
    ap.add_argument('--feed-bs', type=int, default=4)
    ap.add_argument('--feed-len', type=int, default=16)
    ap.add_argument('--burn', type=int, default=6)
    ap.add_argument('--feed-every', type=int, default=2)
    ap.add_argument('--lr', type=float, default=4e-4)
    ap.add_argument('--lr-base', type=float, default=6e-5)
    ap.add_argument('--warmup', type=int, default=300)
    ap.add_argument('--w-sc', type=float, default=1.0)
    ap.add_argument('--w-x', type=float, default=0.5)
    ap.add_argument('--w-mot', type=float, default=0.5)
    ap.add_argument('--w-inv', type=float, default=1.0)
    ap.add_argument('--w-tri', type=float, default=0.5)
    ap.add_argument('--w-feed-task', type=float, default=0.5)
    ap.add_argument('--w-align', type=float, default=0.1)
    ap.add_argument('--val-every', type=int, default=750)
    ap.add_argument('--max-minutes', type=float, default=45)
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--no-wandb', action='store_true')
    ap.add_argument('--smoke', type=int, default=0)
    ap.add_argument('--w-len', type=float, default=0.0, help='state-length consistency of the depth scale on feeds')
    ap.add_argument('--feed-frac', type=float, default=0.0, help='fraction of steps that are feed steps (overrides --feed-every if > 0)')
    ap.add_argument('--clip-max-depth', type=float, default=0.0, help='ignore clip depth labels beyond this (m) in all depth losses (0 = off)')
    ap.add_argument('--cov-k', type=int, default=0, help='stage 2: structured depth covariance head with k basis maps (0 = off)')
    ap.add_argument('--w-cov', type=float, default=1.0)
    ap.add_argument('--cov-pts', type=int, default=256)
    ap.add_argument('--init-temporal', default='', help='stage 2: start from this temporal checkpoint (model/ema/crit, non-strict)')
    A = ap.parse_args()
    ck_dir = os.path.join(ENC, 'ckpt', A.name)
    os.makedirs(ck_dir, exist_ok=True)
    t_start = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True

    base, cfg, ck0 = load_model(A.init)
    cfg.model.decode_frame2 = False
    cfg.loss.w.depth_tc = 0.0
    crit = MultiTaskLoss(cfg).to(DEV)
    crit.load_state_dict(ck0['crit'])
    teacher, _, _ = load_model(A.init)
    teacher.eval().requires_grad_(False)
    model = TemporalTeacher(base).to(DEV)
    ema = TemporalTeacher(load_model(A.init)[0]).to(DEV).eval().requires_grad_(False)
    if A.cov_k:
        model.add_cov(A.cov_k); ema.add_cov(A.cov_k); model.to(DEV); ema.to(DEV); ema.requires_grad_(False)
    ema.load_state_dict(model.state_dict())
    if A.init_temporal and not os.path.exists(os.path.join(ENC, 'ckpt', A.name, 'last.pt')):
        ck_t = torch.load(A.init_temporal, map_location='cpu', weights_only=True)
        mk = model.load_state_dict(ck_t['ema'], strict=False)
        ema.load_state_dict(ck_t['ema'], strict=False)
        crit.load_state_dict(ck_t['crit'])
        print(f'[init-temporal] {A.init_temporal} step {ck_t.get("step")} missing {len(mk.missing_keys)} unexpected {len(mk.unexpected_keys)}', flush=True)
        del ck_t
    new = [p for n, p in model.named_parameters() if not n.startswith('base.')]
    opt = torch.optim.AdamW([{'params': model.base.parameters(), 'lr': A.lr_base}, {'params': new, 'lr': A.lr},
                             {'params': crit.parameters(), 'lr': A.lr_base}], weight_decay=0.02)
    base_lrs = [A.lr_base, A.lr, A.lr_base]
    step, best, run_id = 0, 1e9, None
    last = os.path.join(ck_dir, 'last.pt')
    if os.path.exists(last) and not A.smoke:
        ck = torch.load(last, map_location='cpu', weights_only=True)
        model.load_state_dict(ck['model']); ema.load_state_dict(ck['ema']); crit.load_state_dict(ck['crit']); opt.load_state_dict(ck['opt'])
        step, best, run_id = ck['step'], ck['best'], ck.get('wandb_id')
        print(f'[resume] step {step} best {best:.4f}', flush=True)
    run = None
    if not A.no_wandb and not A.smoke:
        import subprocess, wandb
        online = subprocess.run([sys.executable, '-c', 'import wandb; wandb.Api(timeout=20).viewer'], capture_output=True, timeout=60).returncode == 0
        if not online:
            os.environ['WANDB_MODE'] = 'offline'
        run_id = run_id or __import__('uuid').uuid4().hex[:8]
        run = wandb.init(project='vio-encoder', group='teacher', name=A.name, id=run_id, resume='allow', config=vars(A),
                         dir=os.environ['WANDB_DIR'])
        print(f'[wandb] {run_id} {"online" if online else "offline"}', flush=True)

    def save(path, extra=None):
        d = dict(model=model.state_dict(), ema=ema.state_dict(), crit=crit.state_dict(), opt=opt.state_dict(), step=step, best=best,
                 wandb_id=run_id, base_cfg=to_plain(cfg), args=vars(A), **(extra or {}))
        torch.save(d, path + '.tmp'); os.replace(path + '.tmp', path)

    index = cfg.data.index
    global MIDAIR_IDX
    try:
        _src = json.load(open(index))['sources']
        MIDAIR_IDX = _src.index('midair') if 'midair' in _src else -1
    except Exception:
        MIDAIR_IDX = -1
    cl = tdata.clip_loader(index, 'train', A.clip_bs, A.workers, seed=step + 1)
    vl = tdata.clip_loader(index, 'val', 8, 2, seed=123, aug='none', crop_scale=(1.0, 1.0), grey_p=0.0, mblur_p=0.0)
    flights = tdata.train_flights()
    # domain-balanced flight list: replicate so each domain has equal mass
    by = {}
    for fl in flights:
        by.setdefault(fl.domain, []).append(fl)
    mx = max(len(v) for v in by.values())
    bal = [fl for v in by.values() for fl in (v * (mx // len(v) + 1))[:mx]]
    fdl = tdata.feed_loader(bal, A.feed_len, A.feed_bs, 2, seed=step + 7, stride=(1, 2))
    ci, fi = iter(cl), iter(fdl)
    gen = torch.Generator(device=DEV); gen.manual_seed(step + 11)
    model.train(); crit.train()
    tl, t0, nimg = {}, time.time(), 0
    total_steps = A.smoke or A.steps
    while step < total_steps:
        lr_f = min(1.0, (step + 1) / A.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / total_steps)))
        for g_, b_ in zip(opt.param_groups, base_lrs):
            g_['lr'] = b_ * lr_f
        is_feed = (math.floor((step + 1) * A.feed_frac) > math.floor(step * A.feed_frac)) if A.feed_frac > 0 else (step % A.feed_every == A.feed_every - 1)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            if is_feed:
                f = next(fi)
                f = {k: (v.to(DEV, non_blocking=True) if torch.is_tensor(v) else v) for k, v in f.items()}
                loss, terms = feed_step(model, crit, cfg, f, teacher, gen, A)
                nimg += f['img'].shape[0] * f['img'].shape[1]
            else:
                c = next(ci)
                c = {k: (v.to(DEV, non_blocking=True) if torch.is_tensor(v) else v) for k, v in c.items()}
                loss, terms = clip_step(model, crit, cfg, c, gen, A)
                nimg += c['img'].shape[0] * c['img'].shape[1]
        if not torch.isfinite(loss):
            print(f'[warn] non-finite loss at step {step}; skipped', flush=True)
            opt.zero_grad(set_to_none=True); step += 1
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(crit.parameters()), 5.0)
        opt.step()
        with torch.no_grad():
            dcy = min(0.999, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(dcy).add_(pm.detach(), alpha=1 - dcy)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)
        step += 1
        for k, v in terms.items():
            tl.setdefault(k, []).append(float(v))
        tl.setdefault('loss_feed' if is_feed else 'loss_clip', []).append(float(loss))
        tl.setdefault('grad_norm', []).append(float(gn))
        if step % 50 == 0 or A.smoke:
            el = time.time() - t0
            log = {('train/' + k): float(np.mean(v)) for k, v in tl.items()}
            log.update({'lr': opt.param_groups[1]['lr'], 'img_per_s': nimg / el, 'gpu_mem_gb': torch.cuda.max_memory_allocated() / 1e9})
            print(f'[{step}] clip {log.get("train/loss_clip", float("nan")):.3f} feed {log.get("train/loss_feed", float("nan")):.3f} '
                  f'vdir {log.get("train/mot_vdir_deg", float("nan")):.1f} sp {log.get("train/mot_sp_ln", float("nan")):.3f} '
                  f'fvdir {log.get("train/feed_mot_vdir_deg", float("nan")):.1f} fsp {log.get("train/feed_mot_sp_ln", float("nan")):.3f} '
                  f'sc {log.get("train/scale_sd", float("nan")):.3f} tri {log.get("train/feed_tri_bias_abs", float("nan")):.3f} '
                  f'inv {log.get("train/inv_state", float("nan")):.3f} gn {log["train/grad_norm"]:.2f} {log["img_per_s"]:.0f} img/s {log["gpu_mem_gb"]:.1f} GB', flush=True)
            if run:
                run.log(log, step=step)
            tl, t0, nimg = {}, time.time(), 0
        if step % A.val_every == 0 or step == total_steps:
            vr = validate(ema, cfg, crit, vl)
            print(f'[val {step}] ' + ' '.join(f'{k} {v:.4f}' for k, v in vr.items()), flush=True)
            with open(os.path.join(ck_dir, 'val_log.jsonl'), 'a') as fh:
                fh.write(json.dumps({'step': step, **vr}) + '\n')
            if run:
                run.log({('val/' + k): v for k, v in vr.items()}, step=step)
            if vr['score'] < best:
                best = vr['score']
                save(os.path.join(ck_dir, 'best.pt'))
            save(last)
        elif step % 200 == 0:
            save(last)
        if (time.time() - t_start) / 60 > A.max_minutes and step < total_steps and not A.smoke:
            save(last)
            print(f'[turn] {A.max_minutes} min at step {step}: exit 3', flush=True)
            if run:
                run.finish()
            sys.exit(3)
    save(last)
    if run:
        run.finish()
    print('[done]', step, flush=True)
    sys.exit(0)


if __name__ == '__main__':
    main()
