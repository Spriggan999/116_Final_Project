"""Paired comparison of checkpoints on a split: per-flight ATE (net rotation), speed ratio, slow-error share.

    python tools/compare_ckpts.py CKPT_A CKPT_B [...] [--split val]
"""
import argparse, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data, evaluate as ev, model as M

ap = argparse.ArgumentParser(); ap.add_argument('ckpts', nargs='+'); ap.add_argument('--split', default='val')
a = ap.parse_args()
fls = data.load_split(a.split)
res = {}
for c in a.ckpts:
    ck = torch.load(c, map_location='cuda')
    net = (M.TemporalHNet if 'window' in ck['config'] else M.HNetViT)(**ck['config']).cuda(); net.load_state_dict(ck['model']); net.eval()
    ates, ratio, slow, vr = [], [], [], []
    for fl in fls:
        v, r = ev.predict(net, fl, batch=150); g = fl['vel']
        ates.append(ev.ate(fl, ev.integrate(fl, v, r, 'net')))
        sp, sg = np.linalg.norm(v, axis=1), np.linalg.norm(g, axis=1); m = sg > 0.2
        ratio.append(np.median(sp[m] / sg[m]))
        e = v - g; ker = np.ones(40) / 40
        s = np.stack([np.convolve(e[:, i], ker, 'same') for i in range(3)], 1); slow.append((s ** 2).sum() / (e ** 2).sum())
        vr.append(np.sqrt((e ** 2).sum(1).mean()))
    res[c] = np.array(ates)
    print(f'{Path(c).parent.name}/{Path(c).name}: ATE {np.mean(ates):.3f}  vel rmse {np.mean(vr):.3f}  speed ratio median {np.median(ratio):.3f}  slow error share {np.mean(slow):.2f}')
    del net; torch.cuda.empty_cache()
base = a.ckpts[0]
for c in a.ckpts[1:]:
    d = res[c] - res[base]
    print(f'{Path(c).parent.name} - {Path(base).parent.name}: mean {d.mean():+.3f} m (se {d.std(ddof=1) / np.sqrt(len(d)):.3f}), better on {(d < 0).sum()}/{len(d)}')
