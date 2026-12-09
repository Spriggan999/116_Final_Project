"""checks_models.py: the QAT forward, the exported integer network and quant/netgen.run_ref agree. CPU, random weights/inputs."""
import sys
from pathlib import Path
E = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E)); sys.path.insert(0, str(E / 'student'))
import lib  # noqa
import numpy as np
import torch
from lib.config import load_config
import models, ladder
sys.path.insert(0, str(E / 'student' / 'quant'))
import netgen

torch.manual_seed(0)
dev = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
for size, ch in (('S0', 'g'), ('S1', 'g'), ('S1', 'rgb'), ('S1', 'mix1'), ('S1', 'mix2'), ('S2', 'g'), ('S3', 'g')):
    cfg = load_config(None, [f'model.student={size}', f'model.chans={ch}', 'model.qat_start=3', 'data.n_sem=21'])
    m = models.build_student(cfg).to(dev)
    K = torch.tensor([[100., 100., 160., 120.]] * 4, device=dev)
    m.train()
    for i in range(6):          # a few training forwards: BN statistics, then QAT switches on
        a, b = torch.rand(4, 3, 240, 320, device=dev), torch.rand(4, 3, 240, 320, device=dev)
        out = m(a, b, K)
        if i == 5:
            loss = sum(v.float().mean() for k, v in out.items() if torch.is_tensor(v))
            loss.backward()
            gz = [n for n, p in m.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all() or p.grad.abs().sum() == 0]
    m.eval()
    fr = torch.randint(0, 256, (2, 2, 240, 320, 3), dtype=torch.uint8)
    # smooth one pair so activations are not pure noise
    fr[1] = torch.from_numpy(np.clip(np.cumsum(np.random.default_rng(1).normal(0, 6, (2, 240, 320, 3)), 2) + 120, 0, 255).astype(np.uint8))
    img = lambda f: f.permute(0, 3, 1, 2).float().to(dev) / 255.0
    W = models.export_weights(m)
    netgen.check_weights(m.spec, W)
    worst_q, worst_r = 0, 0
    for p in range(2):
        i1, i2 = img(fr[p, 1:2]), img(fr[p, 0:1])        # img1 = older (frame index 1 = prev), img2 = newer (cur)
        with torch.no_grad():
            o_q = m(i1, i2, K[:1])
            m.int_mode = True
            o_i = m(i1, i2, K[:1])
            T = m.trunk_int(m.image(i2), m.image(i1), W)['_int']
            m.int_mode = False
        R = netgen.run_ref(m.spec, W, fr[p, 0].numpy(), fr[p, 1].numpy())
        for l in m.spec['layers']:
            d = (T[l['name']].cpu().long() - R[l['name']]).abs().max().item()
            worst_r = max(worst_r, d)
        dq = ((o_q['head_grid'] - o_i['head_grid']).abs() * 256).max().item()
        worst_q = max(worst_q, dq)
        frac = ((o_q['head_grid'] - o_i['head_grid']).abs() * 256 > 0.5).float().mean().item()
    print(f"{m.spec['name']:9s} params {models.count_student(m)}  int-net vs netgen.run_ref max diff {worst_r}  QAT-float vs int head max {worst_q:.1f} LSB (frac differing {frac:.4f})  no-grad params {gz[:6]}")
