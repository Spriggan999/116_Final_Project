"""Losses for the multi-task pair model. Owner: encteacher.

    crit = MultiTaskLoss(cfg)                       # holds learned task log-variances + class-frequency buffers
    total, terms = compute_losses(batch, out, cfg, crit, teacher_out=None)

Every term is masked by batch['avail'][label] (bool [B]) and by per-pixel validity. A term with no valid
element in the batch is skipped (not in `terms`). `terms` holds detached scalars for logging.

Task weighting: positive losses (rel depth, normals, CE tasks, instance, flow L1, extras, contrastive) get a
learned homoscedastic log-variance s:  w * (exp(-s) * L + s)  (Kendall et al. 2018), s clamped.
Heteroscedastic NLL terms (metric depth, flow NLL, pose) already carry a learned per-element sigma and can be
negative, so they enter with a fixed weight (the per-element sigma is their uncertainty weighting).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

KENDALL = ['depth_rel', 'normals', 'sem', 'inst', 'flow', 'status', 'gravity', 'extras', 'nce', 'vicreg']


# ----------------------------------------------------------------------------- small helpers
def so3_log(R):
    """rotation matrix [B,3,3] -> axis-angle [B,3]"""
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    cos = ((tr - 1) / 2).clamp(-1 + 1e-7, 1 - 1e-7)
    ang = torch.acos(cos)
    vee = torch.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1)
    k = torch.where(ang < 1e-3, 0.5 + ang ** 2 / 12, ang / (2 * torch.sin(ang).clamp(min=1e-7)))
    return vee * k.unsqueeze(1)


def so3_exp(r):
    ang = r.norm(dim=1, keepdim=True).clamp(min=1e-8)
    a = r / ang
    z = torch.zeros_like(a[:, 0])
    Kx = torch.stack([z, -a[:, 2], a[:, 1], a[:, 2], z, -a[:, 0], -a[:, 1], a[:, 0], z], 1).view(-1, 3, 3)
    s, c = torch.sin(ang).view(-1, 1, 1), torch.cos(ang).view(-1, 1, 1)
    return torch.eye(3, device=r.device).unsqueeze(0) + s * Kx + (1 - c) * (Kx @ Kx)


def masked_mean(x, m):
    """mean of x over mask m (broadcastable); returns (value, has_any)"""
    m = m.expand_as(x)
    n = m.sum()
    return torch.where(m, x, torch.zeros_like(x)).sum() / n.clamp(min=1.0), bool(n > 0)


def depth_tc_residual(batch, out, cfg):
    """temporal scale consistency (v2): ln z of frame-1 predicted points moved into frame 2 by the GT pose, minus the frame-2
    predicted ln depth sampled at the GT correspondence. Returns (e [B,1,H,W], mask [B,1,H,W]) or None.
    Conventions: X_c1 = R X_c2 + t  ->  X_c2 = R^T (X_c1 - t); flow frame 1 -> 2 in full-res px on the frame-1 grid."""
    if 'depth_log2' not in out:
        return None
    av = batch['avail']
    B, _, H, W = batch['img1'].shape
    m = flow_valid(batch).unsqueeze(1) & valid_depth(batch, cfg) & av['pose'].view(B, 1, 1, 1)
    if not m.any():
        return None
    K = batch['K'].float()
    v, u = torch.meshgrid(torch.arange(H, device=K.device, dtype=torch.float32), torch.arange(W, device=K.device, dtype=torch.float32), indexing='ij')
    x = (u.unsqueeze(0) - K[:, 2].view(B, 1, 1)) / K[:, 0].view(B, 1, 1)
    y = (v.unsqueeze(0) - K[:, 3].view(B, 1, 1)) / K[:, 1].view(B, 1, 1)
    z1 = torch.exp(out['depth_log'].float()[:, 0].clamp(-5, 7))
    X1 = torch.stack([x * z1, y * z1, z1], 1)                                                  # B,3,H,W
    R, t = batch['R'].float(), batch['t'].float()
    X2 = torch.einsum('bji,bjhw->bihw', R, X1 - t.view(B, 3, 1, 1))
    z2 = X2[:, 2:3]
    fl = torch.nan_to_num(batch['flow'].float(), 0.0, 0.0, 0.0)
    gx, gy = u.unsqueeze(0) + fl[:, 0], v.unsqueeze(0) + fl[:, 1]
    inb = ((gx >= 0) & (gx <= W - 1) & (gy >= 0) & (gy <= H - 1)).unsqueeze(1)
    grid = torch.stack([2 * gx / max(W - 1, 1) - 1, 2 * gy / max(H - 1, 1) - 1], -1)
    d2 = F.grid_sample(out['depth_log2'].float(), grid, mode='bilinear', padding_mode='border', align_corners=True)
    m = m & inb & (z2 > 0.05)
    e = torch.where(m, torch.log(z2.clamp(min=0.05)) - d2, torch.zeros_like(d2)).clamp(-2, 2)
    return e, m


def per_image_mean(x, m, min_n=100):
    """mean of x over mask m per image [B] and validity [B]"""
    n = m.flatten(1).sum(1)
    return torch.where(m, x, torch.zeros_like(x)).flatten(1).sum(1) / n.clamp(min=1), n > min_n


def sample_at(feat, pts, H, W):
    """feat [B,C,h,w], pts [B,N,2] full-res pixel coords (x,y) -> [B,N,C]"""
    g = torch.stack([(pts[..., 0] + 0.5) / W * 2 - 1, (pts[..., 1] + 0.5) / H * 2 - 1], -1).unsqueeze(1)
    return F.grid_sample(feat.float(), g.float(), mode='bilinear', padding_mode='border', align_corners=False)[:, :, 0].transpose(1, 2)


def lambda_min(img):
    """Shi-Tomasi corner strength of a 0..1 image [B,3,H,W] -> [B,1,H,W]"""
    g = img.float().mean(1, keepdim=True)
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=img.device).view(1, 1, 3, 3) / 8
    gx = F.conv2d(F.pad(g, (1, 1, 1, 1), mode='replicate'), kx)
    gy = F.conv2d(F.pad(g, (1, 1, 1, 1), mode='replicate'), kx.transpose(2, 3))
    a, b, c = [F.avg_pool2d(t, 5, 1, 2) for t in (gx * gx, gx * gy, gy * gy)]
    return (a + c) / 2 - torch.sqrt(((a - c) / 2) ** 2 + b * b + 1e-12)


def valid_depth(batch, cfg):
    d = batch['depth']
    return (d > cfg.data.min_depth) & (d < cfg.data.max_depth) & torch.isfinite(d) & batch['avail']['depth'].view(-1, 1, 1, 1)


def flow_valid(batch):
    """pixels with a trustworthy flow label"""
    av = batch['avail']['flow'].view(-1, 1, 1)
    fl = batch['flow']
    ok = torch.isfinite(fl).all(1) & (fl.abs().amax(1) < 1000)
    st_av = batch['avail']['status'].view(-1, 1, 1)
    ok = ok & torch.where(st_av, batch['status'] == 0, torch.ones_like(ok))
    return ok & av


def instance_targets(inst, avail, min_px=16, max_frac=0.15, sigma=3.0):
    """inst long [B,H,W] (0 = none) -> centre heatmap [B,1,H,W], offsets [B,2,H,W] (px), fg mask [B,1,H,W]"""
    B, H, W = inst.shape
    dev = inst.device
    inst = inst.long()
    key = inst + torch.arange(B, device=dev).view(B, 1, 1) * (int(inst.max()) + 1)
    uniq, inv, cnt = torch.unique(key, return_inverse=True, return_counts=True)
    n = uniq.numel()
    ys, xs = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32), torch.arange(W, device=dev, dtype=torch.float32), indexing='ij')
    invf = inv.view(-1)
    cx = torch.zeros(n, device=dev).scatter_add_(0, invf, xs.expand(B, H, W).reshape(-1)) / cnt
    cy = torch.zeros(n, device=dev).scatter_add_(0, invf, ys.expand(B, H, W).reshape(-1)) / cnt
    first = torch.zeros(n, device=dev, dtype=torch.long).scatter_reduce_(0, invf, inst.reshape(-1), 'amax', include_self=False)
    bidx = torch.zeros(n, device=dev, dtype=torch.long).scatter_reduce_(
        0, invf, torch.arange(B, device=dev).view(B, 1, 1).expand(B, H, W).reshape(-1), 'amax', include_self=False)
    ok = (first != 0) & (cnt >= min_px) & (cnt <= max_frac * H * W) & avail[bidx]
    fg = ok[inv]
    off = torch.stack([cx[inv] - xs, cy[inv] - ys], 1) * fg.unsqueeze(1)
    heat = torch.zeros(B, H, W, device=dev)
    if ok.any():
        heat[bidx[ok], cy[ok].round().long().clamp(0, H - 1), cx[ok].round().long().clamp(0, W - 1)] = 1.0
        r = int(3 * sigma)
        k = torch.exp(-torch.arange(-r, r + 1, device=dev, dtype=torch.float32) ** 2 / (2 * sigma ** 2))
        heat = F.conv2d(heat.unsqueeze(1), k.view(1, 1, 1, -1), padding=(0, r))
        heat = F.conv2d(heat, k.view(1, 1, -1, 1), padding=(r, 0)).clamp(max=1.0)[:, 0]
    return heat.unsqueeze(1), off, fg.unsqueeze(1)


def thing_instances(batch, cfg):
    """instance ids restricted to 'thing' classes (cfg.data.thing_ids); stuff (floor, wall, ground, sky, foliage ...) -> 0.
    Stuff regions have no meaningful centre; without this every pixel is an instance in the rendered data."""
    inst = batch['inst'].long()
    ids = cfg.data.get('thing_ids')
    if not ids:
        return inst
    sem = batch['sem'].long()
    lut = torch.zeros(256, dtype=torch.bool, device=inst.device)
    lut[torch.tensor(list(ids), device=inst.device)] = True
    thing = lut[sem.clamp(0, 255)] | ~batch['avail']['sem'].view(-1, 1, 1)
    return torch.where(thing, inst, torch.zeros_like(inst))


def kp_target(batch, valid):
    """repeatable keypoints: corner in frame 1, flow valid, still a corner at the matched point of frame 2"""
    l1, l2 = lambda_min(batch['img1']), lambda_min(batch['img2'])
    B, _, H, W = l1.shape
    q = lambda l: torch.quantile(l.flatten(1)[:, ::7], 0.8, dim=1).view(B, 1, 1, 1).clamp(min=1e-5)
    ys, xs = torch.meshgrid(torch.arange(H, device=l1.device, dtype=torch.float32), torch.arange(W, device=l1.device, dtype=torch.float32), indexing='ij')
    fl = torch.nan_to_num(batch['flow'].float(), 0.0, 0.0, 0.0)
    g = torch.stack([(xs + fl[:, 0]) / (W - 1) * 2 - 1, (ys + fl[:, 1]) / (H - 1) * 2 - 1], -1).clamp(-2, 2)
    l2w = F.grid_sample(l2, g, mode='bilinear', padding_mode='zeros', align_corners=True)
    return ((l1 > q(l1)) & (l2w > q(l2)) & valid.unsqueeze(1)).float()


# ----------------------------------------------------------------------------- the criterion
class MultiTaskLoss(nn.Module):
    def __init__(self, cfg, student_channels=None, teacher_channels=None):
        super().__init__()
        self.cfg = cfg
        self.logvar = nn.Parameter(torch.zeros(len(KENDALL)))
        self.register_buffer('sem_freq', torch.ones(cfg.data.n_sem) / cfg.data.n_sem)
        self.register_buffer('status_freq', torch.ones(cfg.data.n_status) / cfg.data.n_status)
        self.adapters = None
        if student_channels is not None and teacher_channels is not None:
            self.adapters = nn.ModuleList([nn.Conv2d(s, t, 1) for s, t in zip(student_channels, teacher_channels)])

    # class-balanced weights from a running class frequency (ENet weighting), mean 1
    def _cls_weights(self, buf, target, n, update):
        if update:
            valid = target[(target >= 0) & (target < n)]
            if valid.numel():
                f = torch.bincount(valid, minlength=n).float()
                buf.mul_(0.99).add_(0.01 * f / f.sum())
        w = 1.0 / torch.log(1.02 + buf / buf.sum())
        return w / w.mean()

    def _kendall(self, name, loss, terms, w):
        i = KENDALL.index(name)
        if self.cfg.loss.weighting != 'learned':
            return w * loss
        c = float(self.cfg.loss.logvar_clamp)
        s = self.logvar[i].clamp(-c, c)
        terms['w/' + name] = torch.exp(-s).detach()
        return w * (torch.exp(-s) * loss + s)

    def forward(self, batch, out, teacher_out=None):
        cfg, L, W_ = self.cfg, self.cfg.loss, self.cfg.loss.w
        av = batch['avail']
        terms = {}
        total = out['flow'].new_zeros(())
        B, _, H, Wd = batch['img1'].shape
        dev = batch['img1'].device

        # ---- depth
        vd = valid_depth(batch, cfg)
        if vd.any():
            gl = torch.where(vd, torch.log(batch['depth'].float().clamp(min=1e-3)), torch.zeros_like(out['depth_rel'].float()))
            m = vd.float()
            n = m.sum((1, 2, 3))
            ok = n > 100
            d = torch.where(vd, out['depth_rel'].float() - gl, torch.zeros_like(gl))
            mu = d.sum((1, 2, 3)) / n.clamp(min=1)
            mu2 = (d * d).sum((1, 2, 3)) / n.clamp(min=1)
            si = torch.sqrt((mu2 - 0.85 * mu * mu).clamp(min=1e-8))
            if ok.any():
                l_si = si[ok].mean()
                da = (d - mu.view(B, 1, 1, 1)) * m
                l_g, k = 0.0, 0
                for s in (1, 2, 4, 8):
                    x, mm = da[:, :, ::s, ::s], m[:, :, ::s, ::s]
                    gx = (x[..., :, 1:] - x[..., :, :-1]).abs() * mm[..., :, 1:] * mm[..., :, :-1]
                    gy = (x[..., 1:, :] - x[..., :-1, :]).abs() * mm[..., 1:, :] * mm[..., :-1, :]
                    l_g = l_g + (gx.sum() + gy.sum()) / mm.sum().clamp(min=1)
                    k += 1
                l_g = l_g / k
                terms['depth_rel'], terms['depth_grad'] = l_si.detach(), l_g.detach()
                total = total + self._kendall('depth_rel', W_.depth_rel * l_si + W_.depth_grad * l_g, terms, 1.0)
            vm = vd & av.get('metric', av['depth']).view(B, 1, 1, 1)       # sources whose depth scale is metric
            if vm.any():
                ls = out['depth_logsig'].float()
                e = torch.where(vm, (out['depth_log'].float() - gl).abs(), torch.zeros_like(gl))
                nll, _ = masked_mean(e * torch.exp(-ls) + ls, vm)
                terms['depth_metric_nll'] = nll.detach()
                terms['depth_metric_l1'] = masked_mean(e, vm)[0].detach()
                total = total + W_.depth_metric * nll
                if W_.get('depth_scale', 0.0) > 0:      # v2: per-image scale bias (the downstream depth-prior error)
                    b_i, ok_i = per_image_mean(out['depth_log'].float() - gl, vm)
                    if ok_i.any():
                        l = b_i[ok_i].abs().mean()
                        terms['depth_scale_abs'] = l.detach()
                        total = total + W_.depth_scale * l
        if W_.get('depth_tc', 0.0) > 0:                 # v2: frame-1 vs frame-2 scale consistency under the GT pose
            r = depth_tc_residual(batch, out, cfg)
            if r is not None:
                b_i, ok_i = per_image_mean(*r)
                if ok_i.any():
                    l = b_i[ok_i].abs().mean()
                    terms['depth_tc_abs'] = l.detach()
                    total = total + W_.depth_tc * l

        # ---- normals
        vn = (batch['normals'].float().norm(dim=1, keepdim=True) > 0.5) & av['normals'].view(B, 1, 1, 1)
        if vn.any():
            cos = (out['normals'].float() * F.normalize(torch.nan_to_num(batch['normals'].float()), dim=1, eps=1e-6)).sum(1, keepdim=True)
            l, _ = masked_mean(1 - cos, vn)
            terms['normals'] = l.detach()
            total = total + self._kendall('normals', l, terms, W_.normals)

        # ---- semantic segmentation + sky
        sem = batch['sem'].long()
        ns = cfg.data.n_sem
        tgt = torch.where((sem >= 0) & (sem < ns) & (sem != cfg.data.sem_ignore) & av['sem'].view(B, 1, 1), sem, torch.full_like(sem, -100))
        if (tgt >= 0).any():
            w = self._cls_weights(self.sem_freq, tgt, ns, self.training)
            l = F.cross_entropy(out['sem'].float(), tgt, weight=w, ignore_index=-100)
            terms['sem'] = l.detach()
            total = total + self._kendall('sem', l, terms, W_.sem)
        extras, has_extra = 0.0, False
        if cfg.data.sky_id >= 0 and (tgt >= 0).any():
            l, _ = masked_mean(F.binary_cross_entropy_with_logits(out['sky'].float()[:, 0], (sem == cfg.data.sky_id).float(), reduction='none'), tgt >= 0)
            terms['sky'] = l.detach()
            extras, has_extra = extras + W_.sky * l, True

        # ---- instances
        if av['inst'].any():
            heat, off, fg = instance_targets(thing_instances(batch, cfg), av['inst'])
            ma = av['inst'].view(B, 1, 1, 1)
            bce = F.binary_cross_entropy_with_logits(out['inst_center'].float(), heat, reduction='none') * (1 + 9 * heat)
            l_c, _ = masked_mean(bce, ma)
            terms['inst_center'] = l_c.detach()
            l = W_.inst_center * l_c
            if fg.any():
                l_o, _ = masked_mean(F.smooth_l1_loss(out['inst_offset'].float() / 16, off / 16, reduction='none'), fg)
                terms['inst_offset'] = l_o.detach()
                l = l + W_.inst_offset * l_o
            total = total + self._kendall('inst', l, terms, 1.0)

        # ---- flow: VALID pixels weight 1; OUT_OF_FRAME / OCCLUDED pixels (geometric flow label still correct) weight L.flow_occ_w
        vf = flow_valid(batch)
        if vf.any():
            gt = torch.nan_to_num(batch['flow'].float(), 0.0, 0.0, 0.0)
            stt = batch['status'].long()
            occ = ((stt == 3) | (stt == 4)) & av['status'].view(B, 1, 1) & av['flow'].view(B, 1, 1) & (gt.abs().amax(1) < 1000)
            wmap = vf.float() + float(L.get('flow_occ_w', 0.25)) * occ.float()
            wsum = wmap.sum().clamp(min=1.0)
            ws = list(L.flow_scales)[-len(out['flows']):]
            ws = [0.1] * (len(out['flows']) - len(ws)) + ws
            l = 0.0
            for wk, f in zip(ws, out['flows']):
                if f.shape[-2:] != (H, Wd):
                    f = F.interpolate(f.float(), size=(H, Wd), mode='bilinear', align_corners=False)
                epe = torch.sqrt(((f.float() - gt) ** 2).sum(1) + 1e-6)
                l = l + wk * (epe * wmap).sum() / wsum
            l = l / sum(ws)
            epe = torch.sqrt(((out['flow'].float() - gt) ** 2).sum(1) + 1e-6)
            terms['flow'] = l.detach()
            terms['flow_epe'] = masked_mean(epe, vf)[0].detach()
            total = total + self._kendall('flow', l, terms, W_.flow)
            ls = out['flow_logsig'].float()[:, 0]
            nll = ((epe * torch.exp(-ls) + 2 * ls) * wmap).sum() / wsum
            terms['flow_nll'] = nll.detach()
            total = total + W_.flow_nll * nll
            if 'kp' in out:
                ma = av['flow'].view(B, 1, 1, 1)
                l, _ = masked_mean(F.binary_cross_entropy_with_logits(out['kp'].float(), kp_target(batch, vf), reduction='none',
                                                                      pos_weight=torch.tensor(3.0, device=dev)), ma)
                terms['kp'] = l.detach()
                extras, has_extra = extras + W_.kp * l, True
        if has_extra:
            total = total + self._kendall('extras', extras, terms, 1.0)

        # ---- unsupervised photometric flow loss on true unlabelled pairs (real): locally normalised grey, robust penalty
        if W_.get('photo', 0.0) > 0 and 'photo' in av and av['photo'].any():
            sel = av['photo']
            def lnorm(x):
                g = x.float().mean(1, keepdim=True)
                mu = F.avg_pool2d(g, 7, 1, 3)
                sd = torch.sqrt((F.avg_pool2d(g * g, 7, 1, 3) - mu * mu).clamp(min=0) + 4e-4)
                return (g - mu) / sd
            a_, b_ = lnorm(batch['img1'][sel]), lnorm(batch['img2'][sel])
            fl = out['flow'].float()[sel]
            n = fl.shape[0]
            ys, xs = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32), torch.arange(Wd, device=dev, dtype=torch.float32), indexing='ij')
            u2, v2 = xs + fl[:, 0], ys + fl[:, 1]
            inside = (u2 > 1) & (u2 < Wd - 2) & (v2 > 1) & (v2 < H - 2)
            bw = F.grid_sample(b_, torch.stack([u2 / (Wd - 1) * 2 - 1, v2 / (H - 1) * 2 - 1], -1), mode='bilinear', padding_mode='border', align_corners=True)
            pv = inside
            diff = torch.pow((a_ - bw).abs()[:, 0] + 0.01, 0.5)
            l_ph, has = masked_mean(diff, pv)
            ex = torch.exp(-8 * (a_[:, :, :, 1:] - a_[:, :, :, :-1]).abs().clamp(max=1) * 0.3)
            ey = torch.exp(-8 * (a_[:, :, 1:, :] - a_[:, :, :-1, :]).abs().clamp(max=1) * 0.3)
            l_sm = ((fl[:, :, :, 1:] - fl[:, :, :, :-1]).abs() * ex).mean() + ((fl[:, :, 1:, :] - fl[:, :, :-1, :]).abs() * ey).mean()
            if has:
                terms['photo'], terms['photo_smooth'] = l_ph.detach(), l_sm.detach()
                total = total + W_.photo * (l_ph + 0.5 * l_sm)

        # ---- flow status
        st = batch['status'].long()
        nst = cfg.data.n_status
        tgt = torch.where((st >= 0) & (st < nst) & av['status'].view(B, 1, 1), st, torch.full_like(st, -100))
        if (tgt >= 0).any():
            w = self._cls_weights(self.status_freq, tgt, nst, self.training)
            l = F.cross_entropy(out['status'].float(), tgt, weight=w, ignore_index=-100)
            terms['status'] = l.detach()
            total = total + self._kendall('status', l, terms, W_.status)

        # ---- pose (NLL with one sigma per quantity)
        ap = av['pose']
        if ap.any():
            ls = out['pose_logsig'].float()
            Rg = torch.where(ap.view(B, 1, 1), batch['R'].float(), torch.eye(3, device=dev).expand(B, 3, 3))
            tg = torch.where(ap.view(B, 1), batch['t'].float(), torch.zeros(B, 3, device=dev))
            e_r = torch.sqrt(((out['pose_rot'].float() - so3_log(Rg)) ** 2).sum(1) + 1e-12)
            nll_r = (e_r * torch.exp(-ls[:, 0]) + ls[:, 0])[ap].mean()
            terms['pose_rot_deg'] = (e_r[ap].mean() * 180 / math.pi).detach()
            total = total + W_.pose_rot * nll_r
            tn = tg.norm(dim=1)
            mt = ap & (tn > 1e-3)
            if mt.any():
                e_d = torch.sqrt(((out['pose_dir'].float() - tg / tn.clamp(min=1e-6).unsqueeze(1)) ** 2).sum(1) + 1e-8)
                e_s = (out['pose_logscale'].float() - torch.log(tn.clamp(min=1e-6))).abs()
                terms['pose_dir_chord'] = e_d[mt].mean().detach()
                total = total + W_.pose_dir * (e_d * torch.exp(-ls[:, 1]) + ls[:, 1])[mt].mean()
                ms = mt & av.get('metric_pose', ap)
                if ms.any():
                    terms['pose_logscale_l1'] = e_s[ms].mean().detach()
                    total = total + W_.pose_scale * (e_s * torch.exp(-ls[:, 2]) + ls[:, 2])[ms].mean()

        # ---- gravity
        if av['gravity'].any():
            gg = torch.where(av['gravity'].view(B, 1), batch['gravity'].float(), torch.ones(B, 3, device=dev))
            l = (1 - (out['gravity'].float() * F.normalize(gg, dim=1)).sum(1))[av['gravity']].mean()
            terms['gravity'] = l.detach()
            total = total + self._kendall('gravity', l, terms, W_.gravity)

        # ---- pixel InfoNCE on ground-truth correspondences
        corr_ok = flow_valid(batch) if 'corr' not in av else (flow_valid({**batch, 'avail': {**av, 'flow': av['corr']}}))
        if W_.nce > 0 and corr_ok.flatten(1).any(1).sum() >= 1:
            N = int(L.nce_points)
            wgt = corr_ok.flatten(1).float() + 1e-8
            idx = torch.multinomial(wgt, N, replacement=True)                       # B,N
            okp = torch.gather(corr_ok.flatten(1), 1, idx)
            p1 = torch.stack([(idx % Wd).float(), (idx // Wd).float()], -1)
            fl = torch.gather(torch.nan_to_num(batch['flow'].float(), 0.0, 0.0, 0.0).flatten(2), 2, idx.unsqueeze(1).expand(B, 2, N)).transpose(1, 2)
            p2 = p1 + fl
            z1 = F.normalize(sample_at(out['emb_px1'], p1, H, Wd), dim=-1).reshape(B * N, -1)
            z2 = F.normalize(sample_at(out['emb_px2'], p2, H, Wd), dim=-1).reshape(B * N, -1)
            logits = z1 @ z2.t() / L.nce_temp
            okf = okp.reshape(-1)
            img = torch.arange(B, device=dev).repeat_interleave(N)
            same = img.unsqueeze(0) == img.unsqueeze(1)
            p2f, p1f = p2.reshape(-1, 2), p1.reshape(-1, 2)
            eye = torch.eye(B * N, device=dev, dtype=torch.bool)
            near = same & ~eye & ((torch.cdist(p2f, p2f) < L.nce_radius) | (torch.cdist(p1f, p1f) < L.nce_radius))
            neg_inf = torch.finfo(logits.dtype).min
            logits = logits.masked_fill(near | ~okf.unsqueeze(0) | ~okf.unsqueeze(1) & ~eye, neg_inf)
            tgt = torch.arange(B * N, device=dev)
            if okf.sum() > 8:
                l = 0.5 * (F.cross_entropy(logits[okf], tgt[okf]) + F.cross_entropy(logits.t()[okf], tgt[okf]))
                terms['nce'] = l.detach()
                terms['nce_acc'] = (logits[okf].argmax(1) == tgt[okf]).float().mean().detach()
                total = total + self._kendall('nce', l, terms, W_.nce)

        # ---- VICReg-style variance / covariance on the image embedding
        if W_.vicreg > 0 and B >= 8:
            z1, z2 = out['emb_img1'].float(), out['emb_img2'].float()
            l_var, l_cov = 0.0, 0.0
            for z in (z1, z2):
                zc = z - z.mean(0)
                l_var = l_var + F.relu(1 - torch.sqrt(zc.var(0) + 1e-4)).mean() / 2
                cov = zc.t() @ zc / (B - 1)
                l_cov = l_cov + (cov - torch.diag(torch.diag(cov))).pow(2).sum() / z.shape[1] / 2
            l_inv = F.mse_loss(z1, z2)
            terms['vic_var'], terms['vic_cov'], terms['vic_inv'] = l_var.detach(), l_cov.detach(), l_inv.detach()
            total = total + self._kendall('vicreg', l_var + 0.04 * l_cov + 0.1 * l_inv, terms, W_.vicreg)

        # ---- distillation from a frozen teacher (students)
        if teacher_out is not None:
            l_f, l_o = distill_losses(out, teacher_out, cfg, self.adapters)
            terms['distill_feat'], terms['distill_out'] = l_f.detach(), l_o.detach()
            total = total + W_.distill_feat * l_f + W_.distill_out * l_o

        terms['total'] = total.detach()
        return total, terms


def distill_losses(out, t_out, cfg, adapters=None):
    """feature term: 1 - cosine between adapter(student level) and teacher level (both frames);
    output term: L1 / cosine / KL between student and teacher predictions."""
    l_f = out['flow'].new_zeros(())
    n = 0
    for lvl in cfg.distill.feat_levels:
        for key in ('feats1', 'feats2'):
            fs, ft = out[key][lvl], t_out[key][lvl].detach()
            if adapters is not None:
                fs = adapters[lvl](fs)
            if fs.shape[-2:] != ft.shape[-2:]:
                fs = F.interpolate(fs, size=ft.shape[-2:], mode='bilinear', align_corners=False)
            if fs.shape[1] == ft.shape[1]:
                l_f = l_f + (1 - F.cosine_similarity(fs.float(), ft.float(), dim=1)).mean()
                n += 1
    l_f = l_f / max(n, 1)
    l_o = out['flow'].new_zeros(())
    names = cfg.distill.outputs

    def rs(x, ref):
        return x if x.shape[-2:] == ref.shape[-2:] else F.interpolate(x.float(), size=ref.shape[-2:], mode='bilinear', align_corners=False)
    for k in names:
        if k not in out or k not in t_out:
            continue
        s, t = out[k].float(), t_out[k].detach().float()
        if s.dim() == 4:
            t = rs(t, s)
            if k == 'flow' and t_out[k].shape[-1] != s.shape[-1]:
                t = t * (s.shape[-1] / t_out[k].shape[-1])
        if k == 'normals':
            l_o = l_o + (1 - (s * t).sum(1)).mean()
        elif k in ('sem', 'status'):
            l_o = l_o + F.kl_div(F.log_softmax(s, 1), F.softmax(t, 1), reduction='none').sum(1).mean()
        elif k == 'flow':
            l_o = l_o + torch.sqrt(((s - t) ** 2).sum(1) + 1e-6).mean() * 0.2
        else:
            l_o = l_o + (s - t).abs().mean()
    return l_f, l_o


_DEFAULT = {}


def compute_losses(batch, out, cfg, crit=None, teacher_out=None):
    """total, terms = compute_losses(batch, out, cfg[, crit, teacher_out]).
    Pass the MultiTaskLoss you optimise (learned task weights); without one, a fixed-weight criterion is used."""
    if crit is None:
        if id(cfg) not in _DEFAULT:
            c = MultiTaskLoss(cfg).to(out['flow'].device)
            c.cfg = cfg
            _DEFAULT[id(cfg)] = c
        crit = _DEFAULT[id(cfg)]
    return crit(batch, out, teacher_out)
