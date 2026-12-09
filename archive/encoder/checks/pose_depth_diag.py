"""Why are pose direction and metric depth the weakest heads?  Owner: encteacher.

    flock gpu.lock $PY checks/pose_depth_diag.py --ckpt ckpt/teacher-s-v1/best.pt --index <snapshot json> \
          --splits val,heldout --batches 12 --out ckpt/teacher-s-v1/diag_pose_depth.json

Per labelled sample: frame gap, |t|, translational parallax (f |t| / median depth, px), rotation angle; translation-direction
error of (a) the model's pose head, (b) an essential matrix (RANSAC) from the MODEL's flow, (c) the same from the GT flow
(what the image motion supports at this baseline). Metric depth: per-image median ln error (scale bias, the number the
downstream depth prior needs) and the within-image spread after removing it.
"""
import argparse, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lib  # noqa: F401
import numpy as np
assert tuple(int(v) for v in np.__version__.split('.')[:2]) >= (2, 3)
import cv2
import torch
from eval import load_model, amp_ctx
from lib.data_iface import make_loader, prepare
from lib.losses import flow_valid, valid_depth, so3_log


def ess_dir(x1, x2, K):
    """unit t of T_c1_c2 (X_c1 = R X_c2 + t) from correspondences; None if degenerate"""
    if len(x1) < 12:
        return None
    Km = np.array([[K[0], 0, K[2]], [0, K[1], K[3]], [0, 0, 1]], np.float64)
    E, m = cv2.findEssentialMat(x1, x2, Km, cv2.RANSAC, 0.999, 0.5)
    if E is None or E.shape != (3, 3):
        return None
    _, Rc, tc, _ = cv2.recoverPose(E, x1, x2, Km, mask=m)
    t = -(Rc.T @ tc).ravel()
    return t / (np.linalg.norm(t) + 1e-12)


def ang(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1, 1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--index', default='')
    ap.add_argument('--splits', default='val,heldout')
    ap.add_argument('--batches', type=int, default=12)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    model, cfg, ck = load_model(a.ckpt)
    if a.index:
        cfg.data.index = a.index
    doms = list(cfg.data.domains)
    rng = np.random.default_rng(0)
    rows = []
    for sp in a.splits.split(','):
        for i, raw in enumerate(make_loader(cfg, sp, train=False, n_batches=a.batches)):
            if i >= a.batches:
                break
            b = prepare(raw, cfg, 'cuda', train=False)
            with torch.no_grad(), amp_ctx(cfg):
                out = model(b['img1'], b['img2'], b['K'])
            B = b['img1'].shape[0]
            vf = flow_valid(b).cpu().numpy()
            vd = valid_depth(b, cfg)
            gl = torch.log(b['depth'].float().clamp(min=1e-3))
            pm = out['depth_log'].float()
            gtf = torch.nan_to_num(b['flow'].float(), 0.0).cpu().numpy()
            pf = out['flow'].float().cpu().numpy()
            K = b['K'].float().cpu().numpy()
            R, t = b['R'].float().cpu().numpy(), b['t'].float().cpu().numpy()
            pdir = out['pose_dir'].float().cpu().numpy()
            av = {k: v.cpu().numpy() for k, v in b['avail'].items()}
            gap = b['gap'].cpu().numpy() if torch.is_tensor(b['gap']) else np.asarray(b['gap'])
            src = b.get('source') or ['?'] * B
            H, W = gtf.shape[-2:]
            for k in range(B):
                r = {'split': sp, 'domain': doms[int(b['domain'][k])] if int(b['domain'][k]) < len(doms) else 'other',
                     'source': src[k], 'gap': int(gap[k])}
                if av['metric'][k] and vd[k].any():
                    e = (pm[k] - gl[k])[vd[k]]
                    bias = float(e.median())
                    r['depth_bias_ln'] = bias
                    r['depth_spread_ln'] = float(1.4826 * (e - bias).abs().median())
                    r['depth_gt_median'] = float(torch.exp(gl[k][vd[k]].median()))
                if av['pose'][k]:
                    tn = float(np.linalg.norm(t[k]))
                    r['t_norm'] = tn
                    r['rot_deg'] = float(np.degrees(np.linalg.norm(so3_log(torch.from_numpy(R[k:k + 1])).numpy())))
                    if 'depth_gt_median' in r:
                        r['parallax_px'] = float(K[k, 0] * tn / r['depth_gt_median'])
                    if tn > 1e-3:
                        tu = t[k] / tn
                        r['dir_model'] = ang(pdir[k] / (np.linalg.norm(pdir[k]) + 1e-12), tu)
                        if av['flow'][k] and vf[k].sum() > 200:
                            ys, xs = np.nonzero(vf[k])
                            sel = rng.choice(len(ys), min(800, len(ys)), replace=False)
                            x1 = np.stack([xs[sel], ys[sel]], 1).astype(np.float64)
                            for tag, fl in (('dir_ess_gtflow', gtf[k]), ('dir_ess_predflow', pf[k])):
                                x2 = x1 + fl[:, ys[sel], xs[sel]].T.astype(np.float64)
                                d = ess_dir(x1, x2, K[k])
                                if d is not None:
                                    r[tag] = ang(d, tu)
                rows.append(r)
        print(f'[diag] {sp}: {len(rows)} rows so far', flush=True)

    def summ(sel):
        o = {'n': len(sel)}
        for key in ('dir_model', 'dir_ess_gtflow', 'dir_ess_predflow', 'depth_bias_ln', 'depth_spread_ln', 'parallax_px', 't_norm'):
            v = np.array([r[key] for r in sel if key in r])
            if len(v):
                o[key] = {'mean': float(v.mean()), 'median': float(np.median(v)), 'n': int(len(v))}
                if key == 'depth_bias_ln':
                    o[key].update({'mean_abs': float(np.abs(v).mean()), 'sd': float(v.std())})
        return o
    rep = {'ckpt': a.ckpt, 'step': ck.get('step'), 'index': cfg.data.index, 'groups': {}}
    for sp in a.splits.split(','):
        R_ = [r for r in rows if r['split'] == sp]
        rep['groups'][f'{sp}/all'] = summ(R_)
        for key, vals in (('domain', sorted(set(r['domain'] for r in R_))), ('source', sorted(set(r['source'] for r in R_))),
                          ('gap', sorted(set(r['gap'] for r in R_)))):
            for v in vals:
                rep['groups'][f'{sp}/{key}={v}'] = summ([r for r in R_ if r[key] == v])
        for lo, hi in ((0, 0.5), (0.5, 1), (1, 2), (2, 4), (4, 8), (8, 1e9)):
            rep['groups'][f'{sp}/parallax={lo}-{hi}px'] = summ([r for r in R_ if lo <= r.get('parallax_px', -1) < hi])
    rep['rows'] = rows
    json.dump(rep, open(a.out, 'w'), indent=1, default=float)
    for g, o in rep['groups'].items():
        f = lambda k: f"{o[k]['median']:.1f}" if k in o else '-'
        db = o.get('depth_bias_ln', {})
        print(f"{g:40s} n={o['n']:4d} par={f('parallax_px'):>6s} dir model/essPred/essGT = {f('dir_model')}/{f('dir_ess_predflow')}/{f('dir_ess_gtflow')}"
              f"  depth bias |mean| {db.get('mean_abs', float('nan')):.3f} sd {db.get('sd', float('nan')):.3f}")


if __name__ == '__main__':
    main()
