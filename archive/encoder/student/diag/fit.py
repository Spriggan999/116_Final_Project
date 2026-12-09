"""Controlled student diagnostics on the fixed pair cache (student/diag/make_cache.py). CPU or GPU, no shared trainer.
Trains ONLY the inference heads (flow + metric log depth, optional flow sigma/validity off) on a ladder student, then reports
per domain on val / heldout: flow EPE vs zero flow vs per-image-mean-flow oracle; metric log-depth L1 vs a constant (train mean).

    $PY student/diag/fit.py NAME --student S1 --chans g [--nblk 4] [--steps 2000] [--bs 64] [--wf 1] [--wd 1] [--qat -1]
        [--gaps 1,2,4] [--device cpu] [--int]       -> student/diag/results/NAME.json
"""
import argparse, json, math, os, sys, time
E = '/var/tmp/realism-94445/enc'
sys.path.insert(0, E); sys.path.insert(0, E + '/student')
import torch
import torch.nn.functional as F

C = '/dev/shm/encstudent-diag'
DOM = ['room', 'warehouse', 'forest', 'real']


def sums(img, step):
    x = img.float()
    if step == 2:
        return x[:, :, 0::2, 0::2] + x[:, :, 0::2, 1::2] + x[:, :, 1::2, 0::2] + x[:, :, 1::2, 1::2]
    return x[:, :, 1::4, 1::4] + x[:, :, 1::4, 2::4] + x[:, :, 2::4, 1::4] + x[:, :, 2::4, 2::4]


def load(split, step, gaps):
    D = torch.load(f'{C}/{split}.pt', weights_only=False)
    keep = torch.isin(D['gap'], torch.tensor(gaps)) & (D['fvalid'].float().flatten(1).mean(1) > 0.05)
    out = {'s1': [], 's2': []}
    idx = keep.nonzero()[:, 0]
    for i in range(0, len(idx), 256):
        j = idx[i:i + 256]
        out['s1'].append(sums(D['img1'][j].permute(0, 3, 1, 2) if D['img1'].shape[-1] == 3 else D['img1'][j], step).half())
        out['s2'].append(sums(D['img2'][j].permute(0, 3, 1, 2) if D['img2'].shape[-1] == 3 else D['img2'][j], step).half())
    out = {k: torch.cat(v) for k, v in out.items()}
    for k in ('K', 'flow', 'fvalid', 'dlog', 'dvalid', 'metric', 'domain', 'gap'):
        out[k] = D[k][idx]
    out['source'] = [D['source'][i] for i in idx.tolist()]
    return out


def make_model(a):
    from lib.config import load_config
    from lib.adapter import finalize_cfg
    from models import build_student, ste, MIX_SHIFT
    cfg = finalize_cfg(load_config(E + '/student/configs/student-S1-main-g-v1.yaml', []))
    cfg.model.student, cfg.model.chans, cfg.model.qat_start = a.student, a.chans, a.qat
    if a.nblk is not None:
        cfg.model.spec_args = {'nblk': a.nblk}
    m = build_student(cfg)

    def image(s, quant=True):          # s: precomputed 3-channel block sums
        s = s.float()
        if m.chans == 'g':
            return s[:, 1:2]
        if m.chans == 'rgb':
            return s
        mi, bi = m.mix_int()
        acc = torch.einsum('bchw,nc->bnhw', s.double(), mi.to(s.device)) + bi
        q = torch.floor((acc + 2.0 ** (MIX_SHIFT - 1)) / 2.0 ** MIX_SHIFT).clamp(0, 1020)
        cont = (torch.einsum('bchw,nc->bnhw', s, m.mix_m.float()) + m.mix_b.float()).clamp(0, 1020)
        return ste(cont, q.float())
    m.image = image
    return m


GSCALE = False


def head(m, s1, s2, K, qat, integer=False):
    """-> flow [B,2,h,w] (full-res px), depth_log [B,1,h,w] on the 4x pooled label grid"""
    x1, x2 = m.image(s1), m.image(s2)
    T = m.trunk_int(x2, x1) if integer else m.trunk(x2, x1, qat)
    y = T['head']
    H, W = s1.shape[-2] * (1 if m.step == 4 else 1), s1.shape[-1]
    lh, lw = 60, 80
    y = F.interpolate(y, size=(lh, lw), mode='bilinear', align_corners=False)
    logf = torch.log(K[:, 0] / m.f_canon).view(-1, 1, 1, 1)
    dl = y[:, 0:1] + logf + 1.0
    if GSCALE:                        # per-image ln-scale offset from the pooled float tail (output 6)
        d = T[m.deep_name]
        g = torch.cat([F.adaptive_avg_pool2d(d, (3, 4)).flatten(1), logf.view(-1, 1)], 1)
        dl = dl + m.glob(g.float())[:, 6].view(-1, 1, 1, 1)
    return y[:, 2:4] * 4.0, dl


def evaluate(m, D, dev, qat, integer, dmean):
    m.eval()
    acc = {}
    with torch.no_grad():
        for i in range(0, len(D['gap']), 128):
            sl = slice(i, i + 128)
            s1, s2, K = D['s1'][sl].to(dev), D['s2'][sl].to(dev), D['K'][sl].to(dev).float()
            fl, dl = head(m, s1, s2, K, qat, integer)
            gt, vf = D['flow'][sl].to(dev).float(), D['fvalid'][sl].to(dev).float()
            dg, dv = D['dlog'][sl].to(dev).float(), D['dvalid'][sl].to(dev).float() * D['metric'][sl].to(dev).view(-1, 1, 1, 1).float()
            epe = (fl - gt).norm(dim=1, keepdim=True)
            z = gt.norm(dim=1, keepdim=True)
            gm = (gt * vf).sum((2, 3), keepdim=True) / vf.sum((2, 3), keepdim=True).clamp(min=1e-6)
            o = (gt - gm).norm(dim=1, keepdim=True)
            de, dc = (dl - dg).abs(), (dmean - dg).abs()
            # per-image median-free scale: mean log error (bias) per image
            bias = ((dl - dg) * dv).sum((1, 2, 3)) / dv.sum((1, 2, 3)).clamp(min=1e-6)
            cbias = ((dmean - dg) * dv).sum((1, 2, 3)) / dv.sum((1, 2, 3)).clamp(min=1e-6)
            for j in range(fl.shape[0]):
                for key in ('all', DOM[int(D['domain'][i + j])], 'g%d' % int(D['gap'][i + j])):
                    a = acc.setdefault(key, [0.0] * 11)
                    w, wd = vf[j].sum().item(), dv[j].sum().item()
                    a[0] += (epe[j] * vf[j]).sum().item(); a[1] += (z[j] * vf[j]).sum().item(); a[2] += (o[j] * vf[j]).sum().item(); a[3] += w
                    a[4] += (de[j] * dv[j]).sum().item(); a[5] += (dc[j] * dv[j]).sum().item(); a[6] += wd
                    if wd > 0:
                        a[7] += abs(bias[j].item()); a[8] += 1; a[9] += abs(cbias[j].item())
    res = {}
    for k, a in acc.items():
        res[k] = dict(epe=a[0] / max(a[3], 1), epe_zero=a[1] / max(a[3], 1), epe_meanflow_oracle=a[2] / max(a[3], 1),
                      dlog_l1=a[4] / max(a[6], 1) if a[6] else None, dlog_l1_const=a[5] / max(a[6], 1) if a[6] else None,
                      dlog_abs_img_bias=a[7] / max(a[8], 1) if a[8] else None,
                      dlog_abs_img_bias_const=a[9] / max(a[8], 1) if a[8] else None)
    m.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name'); ap.add_argument('--student', default='S1'); ap.add_argument('--chans', default='g')
    ap.add_argument('--nblk', type=int, default=None); ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--bs', type=int, default=64); ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--wf', type=float, default=1.0); ap.add_argument('--wd', type=float, default=1.0)
    ap.add_argument('--qat', type=int, default=-1); ap.add_argument('--gaps', default='1,2,4')
    ap.add_argument('--device', default='cpu'); ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--eval-only', default=''); ap.add_argument('--gscale', action='store_true'); ap.add_argument('--train-cache', default='train'); ap.add_argument('--eval-every', type=int, default=500)
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
    global GSCALE; GSCALE = a.gscale
    gaps = [int(g) for g in a.gaps.split(',')]
    dev = a.device
    m = make_model(a).to(dev)
    step = m.step
    tr, va, ho = load(a.train_cache, step, gaps), load('val', step, gaps), load('heldout', step, gaps)
    mtr = tr['metric'].view(-1, 1, 1, 1).float() * tr['dvalid'].float()
    dmean = float((tr['dlog'].float() * mtr).sum() / mtr.sum())
    print(f'[{a.name}] train {len(tr["gap"])} val {len(va["gap"])} heldout {len(ho["gap"])} dmean {dmean:.3f}', flush=True)
    if a.eval_only:                 # re-evaluate saved weights: --eval-only /dev/shm/encstudent-diag/NAME.pt
        m.load_state_dict(torch.load(a.eval_only, weights_only=True)); a.steps = 0
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
    g = torch.Generator().manual_seed(a.seed)
    n = len(tr['gap']); t0 = time.time(); hist = []
    for it in range(1, a.steps + 1):
        lr = a.lr * min(1.0, it / 100) * 0.5 * (1 + math.cos(math.pi * it / a.steps))
        for pg in opt.param_groups: pg['lr'] = lr
        j = torch.randint(0, n, (a.bs,), generator=g)
        s1, s2, K = tr['s1'][j].to(dev), tr['s2'][j].to(dev), tr['K'][j].to(dev).float()
        qat = a.qat >= 0 and it >= a.qat
        fl, dl = head(m, s1, s2, K, qat)
        gt, vf = tr['flow'][j].to(dev).float(), tr['fvalid'][j].to(dev).float()
        dg = tr['dlog'][j].to(dev).float(); dv = tr['dvalid'][j].to(dev).float() * tr['metric'][j].to(dev).view(-1, 1, 1, 1).float()
        lf = ((fl - gt).pow(2).sum(1, keepdim=True) + 1e-6).sqrt().mul(vf).sum() / vf.sum().clamp(min=1)
        ld = (dl - dg).abs().mul(dv).sum() / dv.sum().clamp(min=1)
        loss = a.wf * lf + a.wd * ld
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
        if it % 100 == 0:
            print(f'[{a.name}] {it} flow {lf.item():.3f} dlog {ld.item():.3f} ({time.time() - t0:.0f}s)', flush=True)
        if it % a.eval_every == 0 or it == a.steps:
            r = evaluate(m, va, dev, qat, False, dmean)['all']
            hist.append(dict(step=it, **r)); print(f'[{a.name}] val {it} ' + ' '.join(f'{k}={v:.3f}' for k, v in r.items() if v is not None), flush=True)
    qat = a.qat >= 0
    res = dict(args=vars(a), dmean=dmean, hist=hist if not a.eval_only else [], secs=time.time() - t0,
               val=evaluate(m, va, dev, qat, False, dmean), heldout=evaluate(m, ho, dev, qat, False, dmean))
    if qat:
        res['val_int'] = evaluate(m, va, dev, qat, True, dmean)
    os.makedirs(E + '/student/diag/results', exist_ok=True)
    json.dump(res, open(f'{E}/student/diag/results/{a.name}.json', 'w'), indent=1)
    torch.save(m.state_dict(), f'/dev/shm/encstudent-diag/{a.name}.pt')
    for sp in ('val', 'heldout'):
        for k, r in res[sp].items():
            print(f'[{a.name}] {sp:7s} {k:9s} ' + ' '.join(f'{kk}={v:.3f}' for kk, v in r.items() if v is not None))


if __name__ == '__main__':
    main()
