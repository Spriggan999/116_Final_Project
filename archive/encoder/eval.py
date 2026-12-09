"""Evaluation. Owner: encteacher.

    from eval import evaluate
    res, panels = evaluate(model, 'val', cfg, max_batches=20, colours=('rgb', 'grey'), n_panels=4)

res keys: '<colour>/<group>/<task>_<metric>' with group in {all, <domain>, heldout, heldout-<domain>, src-<source>},
plus '<colour>/calib/...', '<colour>/collapse/...', '<colour>/class/...'.  Every metric is reported twice: RGB input
and grey-replicated input (Addendum 2).

CLI (full report incl. linear probes, baselines, sim-to-real):
    python eval.py --ckpt ckpt/teacher-s-v1/best.pt --splits val,test --probes --baselines --real <feeds dir> --out report.json
"""
import argparse, json, math, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: F401  (safe numpy first)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from lib.config import load_config, to_ad, to_plain
from lib.model import build_model, count_params
from lib.metrics import Evaluator, summary_score, collapse_stats
from lib.data_iface import make_loader, prepare
from lib.viz import make_panels


def amp_ctx(cfg):
    if not cfg.train.amp:
        return torch.autocast('cuda', enabled=False)
    return torch.autocast('cuda', dtype=torch.bfloat16 if cfg.train.amp_dtype == 'bf16' else torch.float16)


@torch.no_grad()
def evaluate(model, split, cfg=None, max_batches=None, colours=('rgb', 'grey'), n_panels=0, device='cuda', crit=None):
    """split: split name (a loader is built) or an iterable of batches. Returns (flat metrics dict, panels list)."""
    cfg = cfg or model.cfg
    loader = make_loader(cfg, split, train=False, device=device, n_batches=max_batches) if isinstance(split, str) else split
    was = model.training
    model.eval()
    evs = {c: Evaluator(cfg) for c in colours}
    panels = []
    lsum, ln = {}, 0
    for i, raw in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        for c in colours:
            g = torch.Generator(device=device).manual_seed(1000 + i)
            b = prepare(raw, cfg, device, train=False, colour=c, gen=g)
            with amp_ctx(cfg):
                out = model(b['img1'], b['img2'], b['K'])
            evs[c].update(b, out)
            if c == colours[0]:
                if crit is not None:
                    crit_was = crit.training
                    crit.eval()
                    _, terms = crit(b, out)
                    crit.train(crit_was)
                    for k, v in terms.items():
                        lsum[k] = lsum.get(k, 0.0) + float(v)
                    ln += 1
                if i == 0 and n_panels:
                    panels = make_panels(b, out, cfg, n_panels)
    res = {}
    for c, ev in evs.items():
        for k, v in ev.compute().items():
            res[f'{c}/{k}'] = v
        res[f'{c}/all/score'] = summary_score({k[len(c) + 1:]: v for k, v in res.items() if k.startswith(c + '/')})
    for k, v in lsum.items():
        res[f'loss/{k}'] = v / max(ln, 1)
    model.train(was)
    return res, panels


# ----------------------------------------------------------------------------- checkpoints
def load_model(ckpt_path, device='cuda', use_ema=True):
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    cfg = to_ad(ck['cfg'])
    cfg.encoder.pretrained = None
    model = build_model(cfg)
    sd = ck['ema'] if use_ema and ck.get('ema') is not None else ck['model']
    model.load_state_dict(sd)
    model.cfg = cfg
    return model.to(device).eval(), cfg, ck


# ----------------------------------------------------------------------------- linear probes
class Probe(nn.Module):
    """1x1 conv per task on frozen stride-8 features (stride-16 upsampled and concatenated)."""
    def __init__(self, c, cfg):
        super().__init__()
        self.depth = nn.Conv2d(c, 1, 1)
        self.normals = nn.Conv2d(c, 3, 1)
        self.sem = nn.Conv2d(c, cfg.data.n_sem, 1)
        self.flow = nn.Conv2d(2 * c, 2, 1)

    def forward(self, f1, f2, size):
        up = lambda x: F.interpolate(x.float(), size=size, mode='bilinear', align_corners=False)
        return {'depth': up(self.depth(f1)), 'normals': F.normalize(up(self.normals(f1)), dim=1, eps=1e-6),
                'sem': up(self.sem(f1)), 'flow': up(self.flow(torch.cat([f1, f2], 1))) * 8.0}


def _probe_feats(model, b, cfg):
    with torch.no_grad(), amp_ctx(cfg):
        B = b['img1'].shape[0]
        fs = model.encode(torch.cat([b['img1'], b['img2']], 0))
        f = torch.cat([fs[1], F.interpolate(fs[2], size=fs[1].shape[-2:], mode='bilinear', align_corners=False)], 1).float()
        f = f / (f.flatten(2).std(dim=2).mean(0).view(1, -1, 1, 1) + 1e-6)     # per-channel scale (batch statistic)
    return f[:B], f[B:]


def _repeat_batches(loader):
    """Repeat finite training epochs without retaining batches or decoded tensors."""
    while True:
        seen = False
        for raw in loader:
            seen = True
            yield raw
        if not seen:
            raise ValueError('linear probe training loader contains no batches')


def linear_probe(model, cfg, steps=600, val_batches=10, device='cuda', seed=0, lr=3e-3):
    """Train linear heads on frozen encoder features; returns val metrics (rel depth, normals, mIoU, flow EPE)."""
    from lib.losses import valid_depth, flow_valid
    torch.manual_seed(seed)
    model.eval()
    c = model.channels[1] + model.channels[2]
    probe = Probe(c, cfg).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)

    def losses(b, o, metrics=False):
        B, _, H, W = b['img1'].shape
        av = b['avail']
        out = {}
        vd = valid_depth(b, cfg)
        gl = torch.where(vd, torch.log(b['depth'].float().clamp(min=1e-3)), torch.zeros_like(o['depth']))
        # scale-invariant: remove per-image mean log difference
        d = torch.where(vd, o['depth'] - gl, torch.zeros_like(gl))
        mu = d.flatten(1).sum(1) / vd.flatten(1).sum(1).clamp(min=1)
        da = torch.where(vd, d - mu.view(B, 1, 1, 1), torch.zeros_like(d))
        n = vd.sum().clamp(min=1)
        out['depth'] = da.abs().sum() / n
        vn = (torch.nan_to_num(b['normals'].float()).norm(dim=1) > 0.5) & av['normals'].view(B, 1, 1)
        cos = (o['normals'] * F.normalize(torch.nan_to_num(b['normals'].float()), dim=1, eps=1e-6)).sum(1)
        out['normals'] = torch.where(vn, 1 - cos, torch.zeros_like(cos)).sum() / vn.sum().clamp(min=1)
        sem = b['sem'].long()
        tgt = torch.where((sem >= 0) & (sem < cfg.data.n_sem) & av['sem'].view(B, 1, 1), sem, torch.full_like(sem, -100))
        out['sem'] = F.cross_entropy(o['sem'], tgt, ignore_index=-100) if (tgt >= 0).any() else o['sem'].sum() * 0
        vf = flow_valid(b)
        epe = (o['flow'] - torch.nan_to_num(b['flow'].float(), 0.0, 0.0, 0.0)).norm(dim=1)
        out['flow'] = torch.where(vf, epe, torch.zeros_like(epe)).sum() / vf.sum().clamp(min=1)
        if metrics:
            m = {'probe_depth_absrel_si': float((torch.where(vd, (torch.exp(da) - 1).abs(), torch.zeros_like(da))).sum() / n),
                 'probe_normal_mean_deg': float(torch.where(vn, torch.rad2deg(torch.acos(cos.clamp(-1, 1))), torch.zeros_like(cos)).sum() / vn.sum().clamp(min=1)),
                 'probe_flow_epe': float(out['flow'])}
            pred = o['sem'].argmax(1)
            ok = tgt >= 0
            conf = torch.bincount(tgt[ok] * cfg.data.n_sem + pred[ok], minlength=cfg.data.n_sem ** 2).view(cfg.data.n_sem, -1)
            return m, conf.cpu()
        return out

    train = make_loader(cfg, cfg.data.train_split, train=True, device=device, seed=777)
    it = iter(_repeat_batches(train))
    for s in range(steps):
        b = prepare(next(it), cfg, device, train=False)
        f1, f2 = _probe_feats(model, b, cfg)
        l = losses(b, probe(f1, f2, b['img1'].shape[-2:]))
        loss = l['depth'] + l['normals'] + l['sem'] + 0.1 * l['flow']
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step()
    acc, conf, n = {}, 0, 0
    with torch.no_grad():
        for i, raw in enumerate(make_loader(cfg, cfg.data.val_split, train=False, device=device, n_batches=val_batches)):
            if i >= val_batches:
                break
            b = prepare(raw, cfg, device, train=False)
            f1, f2 = _probe_feats(model, b, cfg)
            m, c_ = losses(b, probe(f1, f2, b['img1'].shape[-2:]), metrics=True)
            # parameter-free matching probe: soft-argmax of local cosine similarity (radius 4 at stride 8 = +-32 px)
            from lib.model import local_corr
            a_, b_ = F.normalize(f1, dim=1), F.normalize(f2, dim=1)
            corr = local_corr(a_, b_, 4) * a_.shape[1]
            p = torch.softmax(corr * 30.0, 1)
            dx = torch.arange(-4, 5, device=p.device, dtype=p.dtype).repeat(9)
            dy = torch.arange(-4, 5, device=p.device, dtype=p.dtype).repeat_interleave(9)
            fl = torch.stack([(p * dx.view(1, -1, 1, 1)).sum(1), (p * dy.view(1, -1, 1, 1)).sum(1)], 1) * 8.0
            fl = F.interpolate(fl, size=b['img1'].shape[-2:], mode='bilinear', align_corners=False)
            gtf = torch.nan_to_num(b['flow'].float(), 0.0, 0.0, 0.0)
            vfm = flow_valid(b) & (gtf.abs().amax(1) < 28)
            if vfm.any():
                m['probe_match_epe'] = float((fl - gtf).norm(dim=1)[vfm].mean())
                m['probe_match_epe_zero'] = float(gtf.norm(dim=1)[vfm].mean())
            for k, v in m.items():
                acc[k] = acc.get(k, 0.0) + v
            conf, n = conf + c_, n + 1
    res = {k: v / max(n, 1) for k, v in acc.items()}
    conf = conf.double()
    tp = torch.diag(conf)
    iou = tp / (conf.sum(0) + conf.sum(1) - tp).clamp(min=1)
    res['probe_sem_miou'] = float(iou[conf.sum(1) > 0].mean())
    return res


def probe_vs_random(model, cfg, steps=600, device='cuda'):
    """linear probes on the trained encoder and on a randomly initialised encoder of the same architecture"""
    import copy
    print(f'[eval] trained-encoder probe: {steps} steps', flush=True)
    trained = linear_probe(model, cfg, steps, device=device)
    c2 = copy.deepcopy(cfg)
    c2.encoder.pretrained = None
    torch.manual_seed(1234)
    rnd = build_model(c2).to(device).eval()
    print(f'[eval] random-encoder probe: {steps} steps', flush=True)
    random = linear_probe(rnd, cfg, steps, device=device)
    return {'trained': trained, 'random': random}


# ----------------------------------------------------------------------------- classical baselines
def classical_flow_baselines(cfg, split, max_batches=5, device='cuda'):
    """Farneback and pyramidal LK (dense grid) flow EPE on valid pixels, per domain (CPU, cv2)."""
    import cv2
    from lib.losses import flow_valid
    doms = list(cfg.data.domains)
    acc = {}
    for i, raw in enumerate(make_loader(cfg, split, train=False, device=device, n_batches=max_batches)):
        if i >= max_batches:
            break
        b = prepare(raw, cfg, device, train=False)
        vf = flow_valid(b).cpu().numpy()
        gt = torch.nan_to_num(b['flow'].float(), 0.0, 0.0, 0.0).cpu().numpy()
        g1 = (b['img1'].mean(1) * 255).clamp(0, 255).byte().cpu().numpy()
        g2 = (b['img2'].mean(1) * 255).clamp(0, 255).byte().cpu().numpy()
        for k in range(g1.shape[0]):
            if not vf[k].any():
                continue
            fb = cv2.calcOpticalFlowFarneback(g1[k], g2[k], None, 0.5, 4, 21, 3, 7, 1.5, 0)
            e_fb = np.hypot(fb[..., 0] - gt[k, 0], fb[..., 1] - gt[k, 1])[vf[k]].mean()
            ys, xs = np.mgrid[4:g1.shape[1]:8, 4:g1.shape[2]:8]
            p0 = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32).reshape(-1, 1, 2)
            p1, stt, _ = cv2.calcOpticalFlowPyrLK(g1[k], g2[k], p0, None, winSize=(15, 15), maxLevel=3)
            ok = (stt.ravel() == 1) & vf[k][ys.ravel(), xs.ravel()]
            d = (p1 - p0).reshape(-1, 2)
            e_lk = np.hypot(d[:, 0] - gt[k, 0][ys.ravel(), xs.ravel()], d[:, 1] - gt[k, 1][ys.ravel(), xs.ravel()])
            dn = doms[int(b['domain'][k])] if int(b['domain'][k]) < len(doms) else 'other'
            for g in ('all', dn):
                a = acc.setdefault(g, [0.0, 0.0, 0.0, 0, 0])
                a[0] += e_fb; a[3] += 1
                if ok.any():
                    a[1] += e_lk[ok].mean(); a[2] += ok.mean(); a[4] += 1
    return {g: {'farneback_epe': float(a[0] / max(a[3], 1)), 'lk_epe_tracked': float(a[1] / max(a[4], 1)), 'lk_tracked_frac': float(a[2] / max(a[4], 1)), 'n': int(a[3])} for g, a in acc.items()}


def mean_depth_baseline(cfg, device='cuda', train_batches=20, val_batches=10, split=None):
    """metric depth baseline: one constant = mean log depth of the training set"""
    from lib.losses import valid_depth
    s, n = 0.0, 0
    for i, raw in enumerate(make_loader(cfg, cfg.data.train_split, train=True, device=device, seed=555)):
        if i >= train_batches:
            break
        b = prepare(raw, cfg, device, train=False)
        vd = valid_depth(b, cfg)
        s += float(torch.log(b['depth'].float().clamp(min=1e-3))[vd].sum()); n += int(vd.sum())
    c = s / max(n, 1)
    a, d1, m = 0.0, 0.0, 0
    for i, raw in enumerate(make_loader(cfg, split or cfg.data.val_split, train=False, device=device, n_batches=val_batches)):
        if i >= val_batches:
            break
        b = prepare(raw, cfg, device, train=False)
        vd = valid_depth(b, cfg)
        gl = torch.log(b['depth'].float().clamp(min=1e-3))[vd]
        a += float((torch.exp(c - gl) - 1).abs().sum()); d1 += float((torch.exp((c - gl).abs()) < 1.25).sum()); m += int(vd.sum())
    return {'mean_log_depth': c, 'absrel_metric': a / max(m, 1), 'd1_metric': d1 / max(m, 1)}


# ----------------------------------------------------------------------------- sim-to-real on feed folders
def load_feed(folder, max_frames=None):
    """real2-style feed folder -> frames uint8 [N,H,W] (one channel), K [4], times, gt [N,7] or None"""
    cfgj = json.load(open(os.path.join(folder, 'config.json')))
    H, W = cfgj['height'], cfgj['width']
    fr = np.memmap(os.path.join(folder, 'frames.g8'), dtype=np.uint8, mode='r')
    n = fr.size // (H * W)
    fr = fr[:n * H * W].reshape(n, H, W)
    t = np.fromfile(os.path.join(folder, 'frame_times.f64'), dtype=np.float64)[:n]
    gt = None
    p = os.path.join(folder, 'gt.f64')
    if os.path.exists(p):
        g = np.fromfile(p, dtype=np.float64)
        if g.size == n * 7:
            gt = g.reshape(n, 7)
        elif g.size % 8 == 0:
            gt = g.reshape(-1, 8)
    if max_frames:
        fr, t = fr[:max_frames], t[:max_frames]
    K = np.array([cfgj['fx'], cfgj['fy'], cfgj['cx'], cfgj['cy']], np.float32)
    return fr, K, t, gt, cfgj


@torch.no_grad()
def sim_to_real_flow(model, cfg, folder, gap=1, n_pairs=200, device='cuda', bs=16):
    """predicted flow vs KLT tracks (Shi-Tomasi + pyramidal LK, forward-backward check < 0.5 px) on a real feed."""
    import cv2
    fr, K, t, gt, _ = load_feed(folder)
    n = fr.shape[0]
    idx = np.linspace(0, n - 1 - gap, min(n_pairs, n - gap)).astype(int)
    errs, mags, sig, zero, valid_p, ntr = [], [], [], [], [], 0
    rot_e, rot_id, dir_e, sc_e = [], [], [], []
    from lib.losses import so3_log, so3_exp

    def quat_R(q):          # [x y z w] -> R
        x, y, z, w = [float(v) for v in q]
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    Kt = torch.tensor(K, device=device).unsqueeze(0)
    for s in range(0, len(idx), bs):
        ii = idx[s:s + bs]
        a = torch.from_numpy(np.stack([fr[i] for i in ii])).to(device).float().div(255).unsqueeze(1).expand(-1, 3, -1, -1)
        b = torch.from_numpy(np.stack([fr[i + gap] for i in ii])).to(device).float().div(255).unsqueeze(1).expand(-1, 3, -1, -1)
        with amp_ctx(cfg):
            out = model(a, b, Kt.expand(len(ii), 4))
        fl = out['flow'].float().cpu().numpy()
        sg = torch.exp(out['flow_logsig'].float()[:, 0]).cpu().numpy()
        pv = (out['status'].float().argmax(1) == 0).cpu().numpy()
        if gt is not None and gt.shape[1] == 7:      # gt[k] = T_c0_ck as [x y z qx qy qz qw]; relative T_ci_cj = inv(T_c0_ci) T_c0_cj
            Rp = so3_exp(out['pose_rot'].float()).cpu().numpy()
            dp = out['pose_dir'].float().cpu().numpy()
            lsp = out['pose_logscale'].float().cpu().numpy()
            for k, i in enumerate(ii):
                Ri, Rj = quat_R(gt[i, 3:7]), quat_R(gt[i + gap, 3:7])
                Rij = Ri.T @ Rj
                tij = Ri.T @ (gt[i + gap, :3] - gt[i, :3])
                ang = lambda R: float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
                rot_e.append(ang(Rp[k].T @ Rij)); rot_id.append(ang(Rij))
                tn = float(np.linalg.norm(tij))
                if tn > 0.005:
                    dir_e.append(float(np.degrees(np.arccos(np.clip(np.dot(dp[k], tij / tn), -1, 1)))))
                    sc_e.append(abs(float(lsp[k]) - float(np.log(tn))))
        for k, i in enumerate(ii):
            g1, g2 = np.ascontiguousarray(fr[i]), np.ascontiguousarray(fr[i + gap])
            p0 = cv2.goodFeaturesToTrack(g1, 200, 0.01, 6)
            if p0 is None:
                continue
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(g1, g2, p0, None, winSize=(15, 15), maxLevel=3)
            pb, st2, _ = cv2.calcOpticalFlowPyrLK(g2, g1, p1, None, winSize=(15, 15), maxLevel=3)
            ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (np.abs(pb - p0).reshape(-1, 2).max(1) < 0.5)
            if not ok.any():
                continue
            q0, d = p0.reshape(-1, 2)[ok], (p1 - p0).reshape(-1, 2)[ok]
            x, y = np.clip(q0[:, 0].round().astype(int), 0, fl.shape[3] - 1), np.clip(q0[:, 1].round().astype(int), 0, fl.shape[2] - 1)
            e = np.hypot(fl[k, 0, y, x] - d[:, 0], fl[k, 1, y, x] - d[:, 1])
            errs.append(e); mags.append(np.hypot(d[:, 0], d[:, 1])); sig.append(sg[k, y, x]); valid_p.append(pv[k, y, x])
            ntr += int(ok.sum())
    pose = {}
    if rot_e:
        pose = {'pose_rot_deg': float(np.mean(rot_e)), 'pose_rot_deg_identity': float(np.mean(rot_id)), 'pose_n': len(rot_e)}
        if dir_e:
            pose.update({'pose_dir_deg': float(np.mean(dir_e)), 'pose_dir_deg_median': float(np.median(dir_e)),
                         'pose_logscale_abs': float(np.mean(sc_e)), 'pose_dir_n': len(dir_e)})
    if not errs:
        return {'n_tracks': 0, **pose}
    e, m, s, v = np.concatenate(errs), np.concatenate(mags), np.concatenate(sig), np.concatenate(valid_p)
    return {**pose, 'n_tracks': ntr, 'epe_vs_klt': float(e.mean()), 'epe_median': float(np.median(e)), 'zero_flow_epe': float(m.mean()),
            'inlier_1px': float((e < 1).mean()), 'inlier_3px': float((e < 3).mean()),
            'sigma_logcorr': float(np.corrcoef(np.log(s + 1e-6), np.log(e + 1e-6))[0, 1]),
            'pred_valid_at_tracks': float(v.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--splits', default='val')
    ap.add_argument('--max-batches', type=int, default=0)
    ap.add_argument('--probes', action='store_true')
    ap.add_argument('--probe-steps', type=int, default=600)
    ap.add_argument('--baselines', action='store_true')
    ap.add_argument('--real', default='', help='folder of feed folders (dev split only)')
    ap.add_argument('--out', default='')
    ap.add_argument('--no-ema', action='store_true')
    ap.add_argument('overrides', nargs='*')
    a = ap.parse_args()
    model, cfg, ck = load_model(a.ckpt, use_ema=not a.no_ema)
    for ov in a.overrides:
        k, v = ov.split('=', 1)
        import yaml
        cur = cfg
        for p in k.split('.')[:-1]:
            cur = cur[p]
        cur[k.split('.')[-1]] = yaml.safe_load(v)
    report = {'ckpt': a.ckpt, 'step': ck.get('step'), 'params': count_params(model), 'name': cfg.name,
              'complete': False, 'evaluation': {'max_batches': a.max_batches or None,
              'probe_steps': a.probe_steps if a.probes else 0, 'batch_size': cfg.data.batch_size,
              'index': cfg.data.index}}

    def save_report(stage):
        report['stage'] = stage
        if a.out:
            tmp = a.out + '.tmp'
            with open(tmp, 'w') as f:
                json.dump(report, f, indent=1, default=float)
            os.replace(tmp, a.out)
        print(f'[eval] {stage}', flush=True)

    save_report('started')
    for sp in a.splits.split(','):
        res, panels = evaluate(model, sp, cfg, max_batches=a.max_batches or None, n_panels=4 if a.out else 0)
        report[sp] = res
        if panels and a.out:
            import cv2
            panel_path = os.path.join(os.path.dirname(a.out), 'eval_panel_' + sp + '.jpg')
            if not cv2.imwrite(panel_path, panels[0][..., ::-1]):
                raise OSError('could not write evaluation panel: ' + panel_path)
            report.setdefault('panel_paths', {})[sp] = panel_path
        save_report('validated-' + sp)
    if a.probes:
        report['probes'] = probe_vs_random(model, cfg, a.probe_steps)
        save_report('probes-completed')
    if a.baselines:
        baseline_batches = a.max_batches or 20
        report['baseline_flow'] = {sp: classical_flow_baselines(cfg, sp, max_batches=baseline_batches) for sp in a.splits.split(',')}
        report['baseline_depth'] = mean_depth_baseline(cfg, val_batches=baseline_batches)
        report['evaluation']['baseline_batches'] = baseline_batches
        save_report('baselines-completed')
    if a.real:
        report['real'] = {}
        split_of = {}
        try:        # which feeds were seen (unlabelled, self-supervised) in training: encdata's split of the real index
            for e in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'index', cfg.data.get('real_index', 'real') + '.json')))['entries']:
                split_of[e['scene']] = e['split']
        except Exception:
            pass
        report['real_split'] = split_of
        for f in sorted(os.listdir(a.real)):
            p = os.path.join(a.real, f)
            if os.path.exists(os.path.join(p, 'frames.g8')):
                report['real'][f] = {f'gap{g}': sim_to_real_flow(model, cfg, p, gap=g) for g in (1, 3)}
                save_report('real-feed-' + f)
    report['complete'] = True
    save_report('completed')
    keys = [k for k in report.get(a.splits.split(',')[0], {}) if '/all/' in k]
    for k in sorted(keys):
        print(k, round(report[a.splits.split(',')[0]][k], 4))
    for k in ('probes', 'baseline_flow', 'baseline_depth', 'real'):
        if k in report:
            print(k, json.dumps(report[k], default=float))


if __name__ == '__main__':
    main()
