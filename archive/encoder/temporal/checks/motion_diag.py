"""CPU diagnostic: per-frame motion-head errors of a teacher-t checkpoint on a few val clips, and the spread of its outputs"""
import sys; sys.path[:0] = ['/var/tmp/realism-94445/enc/temporal', '/var/tmp/realism-94445/enc']
import lib, torch, numpy as np, tdata
import ttrain
from eval import load_model
from tmodel import TemporalTeacher
ttrain.DEV = 'cpu'
if __name__ == '__main__':
    torch.set_num_threads(4)
    ck = torch.load(sys.argv[1], map_location='cpu', weights_only=True)
    base, cfg, _ = load_model(ck['args']['init'], device='cpu')
    m = TemporalTeacher(base); m.load_state_dict(ck['model']); m.eval()
    ds = tdata.ClipDataset(cfg.data.index, 'val', aug='none', crop_scale=(1, 1), grey_p=0, mblur_p=0)
    idx = list(range(0, len(ds), max(1, len(ds) // 12)))[:12]
    c = torch.utils.data.default_collate([ds[i] for i in idx])
    B, T = c['img'].shape[:2]
    Pc = ttrain.chain_poses(c['T_k1_k'].float())
    rot = Pc[:, :-1, :3, :3].transpose(-1, -2) @ Pc[:, 1:, :3, :3]
    with torch.no_grad():
        fused, hs, _, _ = m.encode_seq(c['img'], c['K'].float(), rot)
        mo = m.motion_head(hs.flatten(0, 1), c['K'].flatten(0, 1).float())
    v = ttrain.velocities(Pc, c['dt'].float().view(B, 1).expand(B, T - 1)).flatten(0, 1)
    vd = v / v.norm(dim=1, keepdim=True)
    ang = torch.rad2deg(torch.acos((mo['vdir'] * vd).sum(1).clamp(-1, 1))).view(B, T)
    print('step', ck['step'], 'median vdir err per frame index', [round(float(ang[:, k].median()), 1) for k in range(T)])
    print('pred vdir spread (std over samples)', mo['vdir'].std(0).numpy().round(3), 'label spread', vd.std(0).numpy().round(3))
    print('pred mean', mo['vdir'].mean(0).numpy().round(2), 'label mean', vd.mean(0).numpy().round(2))
    print('hs std over batch', float(hs.std(0).mean()), 'lnspeed pred std', float(mo['lnspeed'].std()), 'label', float(torch.log(v.norm(dim=1)).std()))
    # classical check of the flow front-end input: translation direction from the derotated pooled flow (epipolar constraint with
    # the rotation removed: for each cell, ray r and derotated flow d: t . (r x (r + d_n)) = 0 -> smallest eigenvector)
    H, W = 240, 320
    fz = [x.view(B, T, *x.shape[1:]) for x in m.base.encode(c['img'].flatten(0, 1))]
    errs = []
    for k in range(1, T):
        fa = [x[:, k - 1] for x in fz]; fb = [x[:, k] for x in fz]
        ff = m.flow_feat(fa, fb, c['K'][:, k].float(), H, W, rot[:, k - 1], 15, 20)
        der = ff[:, 2:4] * 8
        hh, ww = 15, 20
        yy, xx = torch.meshgrid(torch.arange(hh).float(), torch.arange(ww).float(), indexing='ij')
        u = (xx + 0.5) * (W / ww) - 0.5; v_ = (yy + 0.5) * (H / hh) - 0.5
        Kk = c['K'][:, k].float()
        for b in range(B):
            fx, fy, cx, cy = Kk[b]
            r = torch.stack([(u - cx) / fx, (v_ - cy) / fy, torch.ones_like(u)], -1).view(-1, 3)
            r2 = torch.stack([(u + der[b, 0] - cx) / fx, (v_ + der[b, 1] - cy) / fy, torch.ones_like(u)], -1).view(-1, 3)
            n = torch.cross(r, r2, dim=1)
            ev, V = torch.linalg.eigh(n.T.double() @ n.double())
            t = V[:, 0].float()
            # translation of pair (k-1 -> k) in camera k-1: from chained poses
            P1, P2 = Pc[b, k - 1], Pc[b, k]
            tg = P1[:3, :3].T @ (P2[:3, 3] - P1[:3, 3])
            if tg.norm() > 0.01:
                cs = abs(float(t @ tg / tg.norm()))
                errs.append(np.degrees(np.arccos(min(1, cs))))
    print('classical direction from the GRU flow input (sign-free): median err deg', np.median(errs), 'n', len(errs))
