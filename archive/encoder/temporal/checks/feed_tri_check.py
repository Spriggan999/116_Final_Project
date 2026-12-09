"""feeds: consistency of depth triangulated from v3b flow (k -> k+4) + GT pose with v3b depth, as a function of a GT-pose
frame shift delta (time alignment) and of the pose source (GT vs GT rotation inverted), per domain"""
import sys; sys.path[:0] = ['/var/tmp/realism-94445/enc/temporal', '/var/tmp/realism-94445/enc']
import lib, torch, numpy as np, tdata
from eval import load_model
from ttrain import triangulate
DEV = 'cuda'
if __name__ == '__main__':
    m, cfg, _ = load_model('/var/tmp/realism-94445/enc/ckpt/teacher-s-v3b/best.pt')
    by = {}
    for f in tdata.train_flights():
        by.setdefault(f.domain, []).append(f)
    rng = np.random.default_rng(0)
    for dom, fs in by.items():
        out = {d: [] for d in (-2, -1, 0, 1, 2)}
        for w in range(12):
            f = fs[w % len(fs)]
            a = int(rng.integers(10, f.n - 30))
            ks = np.array([a, a + 6, a + 12])
            fr = f.frames_()
            img = lambda ii: torch.from_numpy(np.stack([fr[i] for i in ii])).to(DEV).float().div(255).unsqueeze(1).expand(-1, 3, -1, -1).contiguous()
            K = torch.tensor(f.K, device=DEV).expand(len(ks), 4)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                o = m(img(ks), img(ks + 4), K, decode_frame2=False)
            for d in out:
                R1, R4 = f.R[ks + d], f.R[ks + 4 + d]; p1, p4 = f.p[ks + d], f.p[ks + 4 + d]
                R = torch.tensor(np.einsum('nji,njk->nik', R1, R4), device=DEV).float()
                t = torch.tensor(np.einsum('nji,nj->ni', R1, p4 - p1), device=DEV).float()
                z, par = triangulate(o['flow'].float(), K, R, t)
                ok = (z > 0) & (par > 1.0)
                e = (o['depth_log'].float() - torch.log(z.clamp(min=0.1)))
                for i in range(len(ks)):
                    if ok[i].sum() > 200:
                        out[d].append(float(e[i][ok[i]].median()))
        print(dom, ' '.join(f'd{d}: med {np.median(v):+.2f} sd {np.std(v):.2f} n{len(v)}' for d, v in out.items() if v), flush=True)
