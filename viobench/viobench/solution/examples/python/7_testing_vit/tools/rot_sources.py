"""Compare rotation sources for integration on a split: the net's rotation rate, raw gyro, and gyro minus a bias
estimated as an EMA of (gyro - net) with several time constants. Also the oracles (true rotation, true velocity).

    python tools/rot_sources.py CKPT [--split val]
"""
import argparse, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data, evaluate as ev, model as M

ap = argparse.ArgumentParser(); ap.add_argument('ckpt'); ap.add_argument('--split', default='val')
a = ap.parse_args()
ck = torch.load(a.ckpt, map_location='cuda')
net = (M.TemporalHNet if 'window' in ck['config'] else M.HNetViT)(**ck['config']).cuda()
net.load_state_dict(ck['model']); net.eval()
TAUS = [5, 10, 20, 40, 80, 0]   # 0 = running mean over the flight
res = {k: [] for k in ['net', 'gyro'] + [f'fused{t:g}' for t in TAUS] + ['true_rot', 'true_vel']}
for fl in data.load_split(a.split):
    v, r = ev.predict(net, fl, batch=150)
    res['net'].append(ev.ate(fl, ev.integrate(fl, v, r, 'net')))
    res['gyro'].append(ev.ate(fl, ev.integrate(fl, v, r, 'gyro')))
    for t in TAUS:
        res[f'fused{t:g}'].append(ev.ate(fl, ev.integrate(fl, v, r, 'fused', tau_b=t)))
    res['true_rot'].append(ev.ate(fl, ev.integrate(fl, v, fl['rot'], 'net')))
    res['true_vel'].append(ev.ate(fl, ev.integrate(fl, fl['vel'], r, 'net')))
print(f'step {ck["step"]}  {a.split}: ' + '  '.join(f'{k} {np.mean(x):.3f}' for k, x in res.items()))
