"""Metrics, calibration and collapse statistics. Owner: encteacher.

    ev = Evaluator(cfg)
    ev.update(batch, out)            # per batch (labels masked by batch['avail'])
    res = ev.compute()               # {'<domain>/<task>_<metric>': float}, domains from cfg.data.domains + 'all'
                                     # (+ 'heldout' / 'src-<name>' groups when the batch carries them)
"""
import math
import numpy as np
import torch
import torch.nn.functional as F
from lib.losses import so3_log, so3_exp, valid_depth, flow_valid, instance_targets, kp_target, thing_instances, depth_tc_residual, per_image_mean


def effective_rank(x):
    """x [N,C] -> (erank, per-dim std tensor). erank = exp(entropy of normalised singular values)."""
    x = x.double()
    x = x - x.mean(0, keepdim=True)
    std = x.std(0)
    s = torch.linalg.svdvals(x)
    p = s / s.sum().clamp(min=1e-12)
    er = torch.exp(-(p * torch.log(p.clamp(min=1e-12))).sum())
    return float(er), std.float()


def collapse_stats(feat_bank):
    """feat_bank: dict name -> [N,C] tensor. Returns flat dict of collapse statistics."""
    res = {}
    for name, x in feat_bank.items():
        if x.shape[0] < 4:
            continue
        er, std = effective_rank(x[:4096])
        C = x.shape[1]
        res[f'collapse/{name}_erank'] = er
        res[f'collapse/{name}_erank_frac'] = er / min(C, x[:4096].shape[0])
        res[f'collapse/{name}_std_mean'] = float(std.mean())
        res[f'collapse/{name}_std_min'] = float(std.min())
        res[f'collapse/{name}_dead_frac'] = float((std < 1e-3 * std.max().clamp(min=1e-12)).float().mean())
    return res


def _pm(x, m):
    """per-sample masked mean: x,m [B,...] -> ([B], has [B])"""
    x = torch.where(m, x, torch.zeros_like(x)).flatten(1).sum(1)
    n = m.flatten(1).sum(1)
    return x / n.clamp(min=1), n > 0


def _median_masked(x, m):
    """per-sample masked median over flattened dims"""
    x = torch.where(m, x, torch.full_like(x, float('nan'))).flatten(1)
    return torch.nanmedian(x, dim=1).values


SIG_BINS = np.concatenate([[0], np.logspace(-2, 2, 13), [np.inf]])


class Evaluator:
    def __init__(self, cfg, inst_samples=4):
        self.cfg = cfg
        self.dom = list(cfg.data.domains)
        self.rows = {}           # metric -> list of (values [n] cpu, group ids list)
        self.groups = []         # per sample: list of group names (lists per update)
        self.conf = {}           # (group, task) -> confusion matrix
        self.sig = {}            # task -> [n_bins, 3] (count, sum sigma, sum err)
        self.logpairs = {'flow': [], 'depth': []}
        self.feats = {}
        self.inst_samples = inst_samples

    # ---------------------------------------------------------------- helpers
    def _groups(self, batch, B):
        d = batch['domain'].tolist()
        g = [['all', self.dom[i] if i < len(self.dom) else f'domain{i}'] for i in d]
        if 'heldout' in batch:
            for i, h in enumerate(batch['heldout'].tolist()):
                if h:
                    g[i].append('heldout')
                    g[i].append('heldout-' + (self.dom[d[i]] if d[i] < len(self.dom) else str(d[i])))
        if 'source' in batch and isinstance(batch['source'], (list, tuple)):
            for i, s in enumerate(batch['source']):
                g[i].append('src-' + str(s))
        return g

    def _add(self, name, vals, ok, groups):
        vals, ok = vals.detach().float().cpu(), ok.detach().cpu()
        self.rows.setdefault(name, []).append((vals, ok, groups))

    def _confusion(self, task, pred, tgt, n, groups):
        """pred,tgt [B,H,W] long; tgt < 0 ignored"""
        for b in range(pred.shape[0]):
            m = tgt[b] >= 0
            if not m.any():
                continue
            c = torch.bincount(tgt[b][m] * n + pred[b][m], minlength=n * n).view(n, n).cpu()
            for g in groups[b]:
                k = (g, task)
                self.conf[k] = self.conf.get(k, torch.zeros(n, n, dtype=torch.long)) + c

    def _sigma(self, task, sigma, err, mask):
        s = sigma[mask].flatten().float().cpu().numpy()
        e = err[mask].flatten().float().cpu().numpy()
        if s.size == 0:
            return
        idx = np.clip(np.digitize(s, SIG_BINS) - 1, 0, len(SIG_BINS) - 2)
        acc = self.sig.setdefault(task, np.zeros((len(SIG_BINS) - 1, 3)))
        np.add.at(acc[:, 0], idx, 1)
        np.add.at(acc[:, 1], idx, s)
        np.add.at(acc[:, 2], idx, e)
        sub = np.random.RandomState(0).choice(s.size, min(s.size, 4000), replace=False)
        self.logpairs[task].append(np.stack([s[sub], e[sub]], 1))

    # ---------------------------------------------------------------- update
    @torch.no_grad()
    def update(self, batch, out):
        cfg = self.cfg
        av = batch['avail']
        B, _, H, W = batch['img1'].shape
        G = self._groups(batch, B)
        dev = batch['img1'].device

        # ---- flow
        vf = flow_valid(batch)
        gt = torch.nan_to_num(batch['flow'].float(), 0.0, 0.0, 0.0)
        epe = (out['flow'].float() - gt).norm(dim=1)
        st = batch['status'].long()
        defined = av['flow'].view(B, 1, 1) & torch.isfinite(batch['flow']).all(1) & \
            torch.where(av['status'].view(B, 1, 1), (st == 0) | (st == 3) | (st == 4), torch.ones_like(vf))
        for name, x, m in (('flow_epe_valid', epe, vf), ('flow_epe_all', epe, defined),
                           ('flow_out1', (epe > 1).float(), vf), ('flow_out3', (epe > 3).float(), vf),
                           ('flow_epe_zero', gt.norm(dim=1), vf), ('flow_gt_mag', gt.norm(dim=1), vf)):
            self._add(name, *_pm(x, m), G)
        sig = torch.exp(out['flow_logsig'].float()[:, 0])
        self._add('flow_nll', *_pm(epe / sig + 2 * torch.log(sig), vf), G)
        self._sigma('flow', sig, epe, vf)

        # ---- flow status / validity
        nst = cfg.data.n_status
        tgt = torch.where((st >= 0) & (st < nst) & av['status'].view(B, 1, 1), st, torch.full_like(st, -1))
        pred = out['status'].float().argmax(1)
        self._confusion('status', pred, tgt, nst, G)
        self._add('validity_acc', *_pm(((pred == 0) == (st == 0)).float(), tgt >= 0), G)

        # ---- depth
        vd = valid_depth(batch, cfg)
        gl = torch.where(vd, torch.log(batch['depth'].float().clamp(min=1e-3)), torch.zeros_like(out['depth_log'].float()))
        has = vd.flatten(1).sum(1) > 100
        vd = vd & has.view(B, 1, 1, 1)
        pm = out['depth_log'].float()
        shift = _median_masked(gl - out['depth_rel'].float(), vd).view(B, 1, 1, 1)
        pr = out['depth_rel'].float() + torch.nan_to_num(shift)
        shift_m = _median_masked(gl - pm, vd).view(B, 1, 1, 1)
        vm = vd & av.get('metric', av['depth']).view(B, 1, 1, 1)
        for tag, p, msk in (('metric', pm, vm), ('rel', pr, vd), ('metric_aligned', pm + torch.nan_to_num(shift_m), vd)):
            ratio = torch.exp((p - gl).abs())
            self._add(f'depth_absrel_{tag}', *_pm((torch.exp(p - gl) - 1).abs(), msk), G)
            self._add(f'depth_d1_{tag}', *_pm((ratio < 1.25).float(), msk), G)
        self._add('depth_rmse_log_metric', *_pm((pm - gl) ** 2, vm), G)
        # flat-depth baselines: constant after median alignment (rel) -- metric baseline is computed in eval.py
        flat = torch.nan_to_num(_median_masked(gl, vd)).view(B, 1, 1, 1).expand_as(gl)
        self._add('depth_absrel_flat', *_pm((torch.exp(flat - gl) - 1).abs(), vd), G)
        self._add('depth_d1_flat', *_pm((torch.exp((flat - gl).abs()) < 1.25).float(), vd), G)
        self._add('depth_gt_log', *_pm(gl, vd), G)
        dsig = torch.exp(out['depth_logsig'].float())
        self._add('depth_nll', *_pm((pm - gl).abs() / dsig + torch.log(dsig), vm), G)
        self._sigma('depth', dsig, (pm - gl).abs(), vm)
        # per-image metric scale bias |median ln error| (what the downstream depth prior needs) and frame-1/frame-2 scale consistency
        self._add('depth_bias_abs', torch.nan_to_num(_median_masked(pm - gl, vm)).abs().flatten(), vm.flatten(1).any(1), G)
        r = depth_tc_residual(batch, out, cfg)
        if r is not None:
            b_i, ok_i = per_image_mean(*r)
            self._add('depth_tc_abs', b_i.abs(), ok_i, G)

        # ---- normals
        nl = torch.nan_to_num(batch['normals'].float())
        vn = (nl.norm(dim=1) > 0.5) & av['normals'].view(B, 1, 1)
        ang = torch.rad2deg(torch.acos((out['normals'].float() * F.normalize(nl, dim=1, eps=1e-6)).sum(1).clamp(-1, 1)))
        self._add('normal_mean_deg', *_pm(ang, vn), G)
        self._add('normal_median_deg', torch.nan_to_num(_median_masked(ang, vn)), vn.flatten(1).any(1), G)
        for th in (11.25, 22.5, 30):
            self._add(f'normal_lt{th:g}', *_pm((ang < th).float(), vn), G)

        # ---- semantics / sky
        sem = batch['sem'].long()
        ns = cfg.data.n_sem
        tgt = torch.where((sem >= 0) & (sem < ns) & (sem != cfg.data.sem_ignore) & av['sem'].view(B, 1, 1), sem, torch.full_like(sem, -1))
        self._confusion('sem', out['sem'].float().argmax(1), tgt, ns, G)
        if cfg.data.sky_id >= 0:
            sky_gt, sky_pr = sem == cfg.data.sky_id, out['sky'].float()[:, 0] > 0
            self._confusion('sky', sky_pr.long(), torch.where(tgt >= 0, sky_gt.long(), tgt), 2, G)

        # ---- pose
        ap = av['pose']
        Rg = torch.where(ap.view(B, 1, 1), batch['R'].float(), torch.eye(3, device=dev).expand(B, 3, 3))
        tg = torch.where(ap.view(B, 1), batch['t'].float(), torch.zeros(B, 3, device=dev))
        Rp = so3_exp(out['pose_rot'].float())
        rot_err = so3_log(Rp.transpose(1, 2) @ Rg).norm(dim=1) * 180 / math.pi
        self._add('pose_rot_deg', rot_err, ap, G)
        self._add('pose_rot_deg_identity', so3_log(Rg).norm(dim=1) * 180 / math.pi, ap, G)
        tn = tg.norm(dim=1)
        mt = ap & (tn > 1e-3)
        cosd = (out['pose_dir'].float() * tg / tn.clamp(min=1e-6).unsqueeze(1)).sum(1).clamp(-1, 1)
        self._add('pose_dir_deg', torch.rad2deg(torch.acos(cosd)), mt, G)
        self._add('pose_logscale_abs', (out['pose_logscale'].float() - torch.log(tn.clamp(min=1e-6))).abs(), mt, G)
        ls = out['pose_logsig'].float()
        self._add('pose_rot_sigma_ratio', torch.deg2rad(rot_err) / torch.exp(ls[:, 0]), ap, G)

        # ---- gravity
        ag = av['gravity']
        gg = torch.where(ag.view(B, 1), batch['gravity'].float(), torch.ones(B, 3, device=dev))
        self._add('gravity_deg', torch.rad2deg(torch.acos((out['gravity'].float() * F.normalize(gg, dim=1)).sum(1).clamp(-1, 1))), ag, G)

        # ---- keypoint repeatability (F1 against the constructed target)
        if 'kp' in out and vf.any():
            tgt_kp = kp_target(batch, vf)[:, 0] > 0.5
            pr_kp = out['kp'].float()[:, 0] > 0
            ma = av['flow'].view(B, 1, 1).expand_as(tgt_kp)
            tp = (tgt_kp & pr_kp & ma).flatten(1).sum(1).float()
            f1 = 2 * tp / ((tgt_kp & ma).flatten(1).sum(1) + (pr_kp & ma).flatten(1).sum(1)).clamp(min=1)
            self._add('kp_f1', f1, av['flow'] & (tgt_kp & ma).flatten(1).any(1), G)

        # ---- instances (first few samples per batch; python loop)
        if av['inst'].any():
            self._instances(batch, out, G)

        # ---- features for collapse statistics
        for i, f in enumerate(out['feats1']):
            self.feats.setdefault(f'f{4 * 2 ** i}_pooled', []).append(f.float().mean((2, 3)).cpu())
        f8 = out['feats1'][1].float()
        idx = torch.randint(0, f8.shape[2] * f8.shape[3], (8,), device=f8.device)
        self.feats.setdefault('f8_pixels', []).append(f8.flatten(2)[:, :, idx].permute(0, 2, 1).reshape(-1, f8.shape[1]).cpu())
        f16 = out['feats1'][2].float()
        idx = torch.randint(0, f16.shape[2] * f16.shape[3], (8,), device=f16.device)
        self.feats.setdefault('f16_pixels', []).append(f16.flatten(2)[:, :, idx].permute(0, 2, 1).reshape(-1, f16.shape[1]).cpu())
        if 'emb_img1' in out:
            self.feats.setdefault('emb_img', []).append(out['emb_img1'].float().cpu())

    def _instances(self, batch, out, G):
        av = batch['avail']['inst']
        B, _, H, W = batch['img1'].shape
        inst_all = thing_instances(batch, self.cfg)
        heat, off, fg = instance_targets(inst_all, av)
        prob = torch.sigmoid(out['inst_center'].float())
        peak = (prob == F.max_pool2d(prob, 7, 1, 3)) & (prob > 0.3)
        ys, xs = torch.meshgrid(torch.arange(H, device=prob.device, dtype=torch.float32), torch.arange(W, device=prob.device, dtype=torch.float32), indexing='ij')
        f1s, ious, oks = torch.zeros(B), torch.zeros(B), torch.zeros(B, dtype=torch.bool)
        done = 0
        for b in range(B):
            if not av[b] or done >= self.inst_samples or not fg[b].any():
                continue
            done += 1
            m = fg[b, 0]
            ids = inst_all[b][m]
            uniq, inv = torch.unique(ids, return_inverse=True)
            gx = xs[m] + off[b, 0][m]
            gy = ys[m] + off[b, 1][m]
            gc = torch.stack([torch.zeros(len(uniq), device=prob.device).scatter_reduce_(0, inv, gx, 'mean', include_self=False),
                              torch.zeros(len(uniq), device=prob.device).scatter_reduce_(0, inv, gy, 'mean', include_self=False)], 1)
            pk = peak[b, 0].nonzero().float().flip(1)            # x,y
            if len(pk) == 0:
                f1s[b], ious[b], oks[b] = 0.0, 0.0, True
                continue
            pk = pk[:256]
            d = torch.cdist(gc, pk)
            tp = int((d.min(1).values < 8).sum())
            tp_p = int((d.min(0).values < 8).sum())
            prec, rec = tp_p / len(pk), tp / len(gc)
            f1s[b] = 2 * prec * rec / max(prec + rec, 1e-9)
            vote = torch.stack([xs[m] + out['inst_offset'][b, 0].float()[m], ys[m] + out['inst_offset'][b, 1].float()[m]], 1)
            assign = torch.cdist(vote, pk).argmin(1)             # predicted group per fg pixel
            inter = torch.zeros(len(uniq), len(pk), device=prob.device)
            inter.index_put_((inv, assign), torch.ones_like(gx), accumulate=True)
            union = inter.sum(1, keepdim=True) + inter.sum(0, keepdim=True) - inter
            ious[b] = (inter / union.clamp(min=1)).max(1).values.mean()
            oks[b] = True
        self._add('inst_center_f1', f1s, oks, G)
        self._add('inst_group_iou', ious, oks, G)
        e = (out['inst_offset'].float() - off).norm(dim=1, keepdim=True)
        self._add('inst_offset_epe', *_pm(e, fg), G)

    # ---------------------------------------------------------------- compute
    def compute(self):
        res = {}
        for name, rows in self.rows.items():
            acc = {}
            for vals, ok, groups in rows:
                for i in range(len(vals)):
                    if ok[i] and math.isfinite(float(vals[i])):
                        for g in groups[i]:
                            a = acc.setdefault(g, [0.0, 0])
                            a[0] += float(vals[i]); a[1] += 1
            for g, (s, n) in acc.items():
                res[f'{g}/{name}'] = s / n
                if name == 'flow_epe_valid':
                    res[f'{g}/n_samples'] = n
        for k in [k for k in res if k.endswith('/depth_rmse_log_metric')]:
            res[k] = math.sqrt(res[k])
        for (g, task), c in self.conf.items():
            c = c.double()
            tp = torch.diag(c)
            iou = tp / (c.sum(0) + c.sum(1) - tp).clamp(min=1)
            present = c.sum(1) > 0
            if task == 'sem':
                res[f'{g}/sem_miou'] = float(iou[present].mean())
                res[f'{g}/sem_acc'] = float(tp.sum() / c.sum().clamp(min=1))
                if g == 'all':
                    for i in range(len(iou)):
                        if present[i]:
                            res[f'class/sem_iou_{i:02d}'] = float(iou[i])
            elif task == 'status':
                res[f'{g}/status_acc'] = float(tp.sum() / c.sum().clamp(min=1))
                res[f'{g}/status_miou'] = float(iou[present].mean())
                rec = tp / c.sum(1).clamp(min=1)
                if g == 'all':
                    for i in range(len(rec)):
                        if present[i]:
                            res[f'class/status_recall_{i}'] = float(rec[i])
            elif task == 'sky':
                res[f'{g}/sky_iou'] = float(iou[1]) if present[1] else float('nan')
        # sigma calibration: ratio mean error / expected error under the predicted sigma, log-log correlation, bins
        for task, acc in self.sig.items():
            exp_k = 2.0 if task == 'flow' else 1.0          # E[r] = 2 sigma (2-D radial Laplace), E|e| = sigma (1-D)
            n = acc[:, 0].sum()
            if n > 0:
                res[f'calib/{task}_err_over_expected'] = float(acc[:, 2].sum() / (exp_k * acc[:, 1].sum() + 1e-12))
                lp = np.concatenate(self.logpairs[task], 0)
                ls, le = np.log(lp[:, 0] + 1e-6), np.log(lp[:, 1] + 1e-6)
                res[f'calib/{task}_logcorr'] = float(np.corrcoef(ls, le)[0, 1]) if ls.std() > 1e-9 and le.std() > 1e-9 else 0.0
                rows = []
                for i in range(acc.shape[0]):
                    if acc[i, 0] > 0:
                        rows.append([float(SIG_BINS[i]), float(SIG_BINS[i + 1]) if np.isfinite(SIG_BINS[i + 1]) else 1e9, int(acc[i, 0]),
                                     float(acc[i, 1] / acc[i, 0]), float(acc[i, 2] / acc[i, 0])])
                res[f'calib/{task}_bins'] = rows          # [sigma_lo, sigma_hi, count, mean sigma, mean error]
        res.update(collapse_stats({k: torch.cat(v, 0) for k, v in self.feats.items()}))
        return res


def summary_score(res, group='all'):
    """lower is better; used to pick the best checkpoint"""
    g = lambda k, d: res.get(f'{group}/{k}', d)
    return (g('flow_epe_valid', 10.0) / 2.0 + g('depth_absrel_metric', 1.0) / 0.2 + g('depth_absrel_rel', 1.0) / 0.1
            + g('normal_mean_deg', 60.0) / 15.0 + (1 - g('sem_miou', 0.0)) / 0.5 + g('pose_rot_deg', 5.0) / 0.5
            + g('pose_dir_deg', 90.0) / 20.0 + (1 - g('status_acc', 0.0)) / 0.2
            + g('depth_bias_abs', 0.0) / 0.1 + g('depth_tc_abs', 0.0) / 0.1)     # v2 (2026-12-05): per-image scale bias + temporal scale consistency
