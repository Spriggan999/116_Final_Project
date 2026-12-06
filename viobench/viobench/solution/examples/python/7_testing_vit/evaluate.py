"""Whole-flight evaluation: run the model on every frame pair, integrate, unaligned ATE (the course's scoring metric).

    python evaluate.py CKPT --split val|test      (prints per-group and mean unaligned ATE for each rotation source)
Rotation sources: 'net' integrates the predicted rotation rate; 'gyro' integrates the raw gyro (camera axes);
'fused' integrates the gyro minus a running bias estimated from (gyro - net) with time constant TAU_B seconds.
"""
import argparse, json
from collections import defaultdict
import numpy as np
import torch
import data, model as M

T_CAM_IMU = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])   # same in every feed (checked on load)


def exp_so3(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


@torch.no_grad()
def predict(net, fl, batch=600, fp32=False):
    """(n-1, 3) vel, (n-1, 3) rot for frames 1..n-1 of one flight (HNetViT or TemporalHNet)."""
    n = len(fl['frames']); vs, rs, fs = [], [], []
    fr = torch.as_tensor(fl['frames']).cuda()
    imu = torch.as_tensor(np.concatenate([fl['imu'][:-1], fl['imu'][1:]], 1)).cuda()
    fx = torch.full((n - 1,), fl['fx'], device='cuda')
    temporal = isinstance(net, M.TemporalHNet)
    bb = net.backbone if temporal else net
    for s in range(1, n, batch):
        e = min(s + batch, n); k = torch.arange(s, e, device='cuda')
        img = torch.stack([fr[k - 1], fr[k]], 1)
        with torch.autocast('cuda', torch.bfloat16, enabled=not fp32):
            v, r, _, st = bb(img, imu[k - 1], fx[k - 1])
            if temporal:
                fs.append(net.inp(st['feat']).float())
        vs.append(v.float().cpu().numpy()); rs.append(r.float().cpu().numpy())
    if not temporal:
        return np.concatenate(vs), np.concatenate(rs)
    f = torch.cat(fs)                                                                     # (n-1, DT)
    W = net.window; m = len(f)
    i = torch.arange(m, device='cuda')[:, None] - (W - 1) + torch.arange(W, device='cuda')[None]   # right-aligned
    valid = i >= 0
    out = []
    for s in range(0, m, batch):
        fw = f[i[s:s + batch].clamp(min=0)] * valid[s:s + batch, :, None]
        with torch.autocast('cuda', torch.bfloat16, enabled=not fp32):
            out.append(net.temporal(fw, valid[s:s + batch])[:, -1].float())
    o = torch.cat(out).cpu().numpy()
    return o[:, :3], o[:, 3:]


def integrate(fl, vel, rot, source='net', tau_b=10.0):
    n = len(fl['frames']); R = np.eye(3); p = np.zeros(3); P = np.zeros((n, 3)); bias = np.zeros(3)
    gyro = fl['imu'][1:, :, 3:6].mean(1) @ T_CAM_IMU.T                                 # (n-1, 3) camera axes
    for k in range(n - 1):
        dt = fl['dt'][k]
        p = p + R @ (vel[k] * dt)
        if source == 'net':
            w = rot[k]
        elif source == 'gyro':
            w = gyro[k]
        else:   # tau_b <= 0: running mean over the whole flight so far (bias assumed constant)
            g = 1.0 / (k + 1) if tau_b <= 0 else dt / tau_b
            bias += g * ((gyro[k] - rot[k]) - bias)
            w = gyro[k] - bias
        R = R @ exp_so3(w * dt)
        P[k + 1] = p
    return P


def ate(fl, P):
    return float(np.sqrt(np.mean(np.sum((P - fl['gt'][:, :3]) ** 2, 1))))


def evaluate(net, flights, sources=('net', 'gyro', 'fused')):
    net.eval(); rows = []
    for fl in flights:
        v, r = predict(net, fl)
        row = dict(name=fl['name'], vel_rmse=float(np.sqrt(np.mean(np.sum((v - fl['vel']) ** 2, 1)))),
                   rot_rmse=float(np.sqrt(np.mean(np.sum((r - fl['rot']) ** 2, 1)))))
        for s in sources:
            row[s] = ate(fl, integrate(fl, v, r, s))
        rows.append(row)
    net.train()
    return rows


def summary(rows, sources=('net', 'gyro', 'fused')):
    g = defaultdict(list)
    for r in rows:
        g[r['name'].split('/')[0]].append(r)
    out = {k: {s: float(np.mean([r[s] for r in v])) for s in sources} for k, v in g.items()}
    out['mean'] = {s: float(np.mean([r[s] for r in rows])) for s in sources}
    out['mean']['vel_rmse'] = float(np.mean([r['vel_rmse'] for r in rows]))
    out['mean']['rot_rmse'] = float(np.mean([r['rot_rmse'] for r in rows]))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('ckpt'); ap.add_argument('--split', default='val')
    ap.add_argument('--out')
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location='cuda')
    net = M.HNetViT(**ck['config']).cuda(); net.load_state_dict(ck['model'])
    rows = evaluate(net, data.load_split(a.split))
    s = summary(rows)
    for k, v in s.items():
        print(f'{k:18s} ' + '  '.join(f'{n} {x:.3f}' for n, x in v.items()))
    if a.out:
        json.dump(dict(rows=rows, summary=s), open(a.out, 'w'), indent=1)
