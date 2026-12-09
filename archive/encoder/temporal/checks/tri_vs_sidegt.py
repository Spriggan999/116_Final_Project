"""quality of the feed depth label (v3b flow k->k+4 + GT pose, parallax-weighted, as in ttrain.feed_step) against the
triangulated-track depth side_gt on dev feeds (CHECK ONLY, nothing is trained on these): per-window median ln(tri/gt), |e| median"""
import sys, os, json; sys.path[:0] = ['/var/tmp/realism-94445/enc/temporal', '/var/tmp/realism-94445/enc']
import lib, torch, numpy as np, tdata
import torch.nn.functional as F
from eval import load_model
from ttrain import triangulate
from embed_eval import load_side, feed_root, SIDE_GT
DEV = 'cuda'
if __name__ == '__main__':
    m, cfg, _ = load_model('/var/tmp/realism-94445/enc/ckpt/teacher-s-v3b/best.pt')
    rng = np.random.default_rng(0)
    for s in ['r3-v7f-dev', 's3-dev', 'real2-dev']:
        root = feed_root(s)
        fls = sorted(x[:-4] for x in os.listdir(os.path.join(SIDE_GT, s)) if x.endswith('.bin'))
        meds, mads, medv = [], [], []
        for w in range(16):
            name = fls[w % len(fls)]
            f = tdata.Flight(os.path.join(root, name), 'x')
            G = load_side(os.path.join(SIDE_GT, s, name + '.bin'))[..., 0]
            a = int(rng.integers(10, f.n - 30))
            ks = np.array([a, a + 5, a + 10])
            fr = f.frames_()
            img = lambda ii: torch.from_numpy(np.stack([fr[i] for i in ii])).to(DEV).float().div(255).unsqueeze(1).expand(-1, 3, -1, -1).contiguous()
            K = torch.tensor(f.K, device=DEV).expand(len(ks), 4)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                o = m(img(ks), img(ks + 4), K, decode_frame2=False)
            R = torch.tensor(np.einsum('nji,njk->nik', f.R[ks], f.R[ks + 4]), device=DEV).float()
            t = torch.tensor(np.einsum('nji,nj->ni', f.R[ks], f.p[ks + 4] - f.p[ks]), device=DEV).float()
            z, par = triangulate(o['flow'].float(), K, R, t)
            pv = torch.softmax(o['status'].float(), 1)[:, 0:1]
            wgt = ((par > 1.0) & (pv > 0.7) & (torch.exp(o['flow_logsig'].float()) < 0.6) & (z > 0)).float()
            lz = torch.where(wgt > 0, torch.log(z.clamp(min=0.1)), torch.zeros_like(z))
            num = F.avg_pool2d(lz, 8); den = F.avg_pool2d(wgt, 8)
            cell = (num / den.clamp(min=1e-6))[:, 0].cpu().numpy(); cv = den[:, 0].cpu().numpy() > 0.3
            hd = F.avg_pool2d(o['depth_log'].float(), 8)[:, 0].cpu().numpy()
            for i, k in enumerate(ks):
                g = G[k]; mm = np.isfinite(g) & cv[i]
                if mm.sum() >= 5:
                    e = cell[i][mm] - g[mm]; meds.append(np.median(e)); mads.append(np.median(np.abs(e - np.median(e))))
                    medv.append(np.median(hd[i][mm] - g[mm]))
        print(f'{s}: tri-vs-sidegt per-image median {np.median(meds):+.3f} sd {np.std(meds):.3f} within-image MAD {np.median(mads):.3f} n {len(meds)} | v3b head on same cells: median {np.median(medv):+.3f} sd {np.std(medv):.3f}', flush=True)
