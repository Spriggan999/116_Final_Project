"""Host C++ vs PyTorch fp32 on whole flights: per-frame outputs and integrated positions (net rotation).

    python tools/compare_host.py CKPT HOST_BIN WEIGHTS FEED_DIR [FEED_DIR ...]
"""
import os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data, evaluate as ev, model as M

ck, binary, weights, dirs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
c = torch.load(ck, map_location='cuda')
net = M.HNetViT(**c['config']).cuda(); net.load_state_dict(c['model']); net.eval()


@torch.no_grad()
def predict_fp32(fl):
    n = len(fl['frames']); fr = torch.as_tensor(fl['frames']).cuda()
    imu = torch.as_tensor(np.concatenate([fl['imu'][:-1], fl['imu'][1:]], 1)).cuda()
    fx = torch.full((n - 1,), fl['fx'], device='cuda'); vs, rs = [], []
    for s in range(1, n, 300):
        k = torch.arange(s, min(s + 300, n), device='cuda')
        v, r, _, _ = net(torch.stack([fr[k - 1], fr[k]], 1), imu[k - 1], fx[k - 1])
        vs.append(v.cpu().numpy()); rs.append(r.cpu().numpy())
    return np.concatenate(vs), np.concatenate(rs)


for d in dirs:
    fl = data.load_flight(d)
    v, r = predict_fp32(fl); P = ev.integrate(fl, v, r, 'net')
    with tempfile.NamedTemporaryFile(suffix='.f64') as tf:
        out = subprocess.run([binary, d, tf.name], capture_output=True, text=True, env=dict(os.environ, VIT_WEIGHTS=weights))
        est = np.fromfile(tf.name).reshape(-1, 13)
    host_ate = float(out.stdout.split()[1])
    print(f"{fl['name']}: torch fp32 ATE {ev.ate(fl, P):.4f}  host ATE {host_ate:.4f}  max |pos diff| {np.abs(est[:, :3] - P).max():.2e} m  "
          f"twist w diff {np.abs(est[1:, 10:13] - r).max():.2e} rad/s")
