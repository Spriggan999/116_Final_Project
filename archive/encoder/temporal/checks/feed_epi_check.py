"""feeds: epipolar residual (px) of v3b flow (k -> k+g) under the GT relative pose, per domain and gap; also with the pose of
the OTHER direction (inverse) to catch convention errors"""
import sys; sys.path[:0] = ['/var/tmp/realism-94445/enc/temporal', '/var/tmp/realism-94445/enc']
import lib, torch, numpy as np, tdata
from eval import load_model
DEV = 'cuda'
H, W = 240, 320


def epi(flow, K, R, t):
    N = flow.shape[0]
    yy, xx = torch.meshgrid(torch.arange(H, device=DEV, dtype=torch.float32), torch.arange(W, device=DEV, dtype=torch.float32), indexing='ij')
    fx, fy, cx, cy = [K[:, i].view(N, 1, 1) for i in range(4)]
    a = torch.stack([(xx - cx) / fx, (yy - cy) / fy, torch.ones(N, H, W, device=DEV)], -1)
    b = torch.stack([(xx + flow[:, 0] - cx) / fx, (yy + flow[:, 1] - cy) / fy, torch.ones(N, H, W, device=DEV)], -1)
    # X_a = R X_b + t -> a ~ R b + t/d : a, R b, t coplanar: a . (t x R b) = 0 ; line in image a: l = t x Rb
    rb = torch.einsum('nij,nhwj->nhwi', R, b)
    l = torch.cross(t.view(N, 1, 1, 3).expand_as(rb), rb, dim=-1)
    num = (a * l).sum(-1).abs()
    den = torch.sqrt(l[..., 0] ** 2 + l[..., 1] ** 2).clamp(min=1e-9)
    return num / den * fx[:, :, :]


if __name__ == '__main__':
    m, cfg, _ = load_model('/var/tmp/realism-94445/enc/ckpt/teacher-s-v3b/best.pt')
    by = {}
    for f in tdata.train_flights():
        by.setdefault(f.domain, []).append(f)
    rng = np.random.default_rng(0)
    for dom, fs in by.items():
        for g in (1, 4):
            res, resi, mag = [], [], []
            for w in range(8):
                f = fs[w % len(fs)]
                a = int(rng.integers(10, f.n - 30))
                ks = np.array([a, a + 7])
                fr = f.frames_()
                img = lambda ii: torch.from_numpy(np.stack([fr[i] for i in ii])).to(DEV).float().div(255).unsqueeze(1).expand(-1, 3, -1, -1).contiguous()
                K = torch.tensor(f.K, device=DEV).expand(len(ks), 4)
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    o = m(img(ks), img(ks + g), K, decode_frame2=False)
                R1, R4 = f.R[ks], f.R[ks + g]; p1, p4 = f.p[ks], f.p[ks + g]
                R = torch.tensor(np.einsum('nji,njk->nik', R1, R4), device=DEV).float()
                t = torch.tensor(np.einsum('nji,nj->ni', R1, p4 - p1), device=DEV).float()
                fl = o['flow'].float()
                res.append(float(epi(fl, K, R, t).median())); resi.append(float(epi(fl, K, R.transpose(1, 2), -t).median()))
                mag.append(float(fl.norm(dim=1).median()))
            print(f'{dom:9s} gap {g}: epipolar residual med px GT {np.median(res):.2f}  inverse-pose {np.median(resi):.2f}  flow med {np.median(mag):.1f} px', flush=True)
