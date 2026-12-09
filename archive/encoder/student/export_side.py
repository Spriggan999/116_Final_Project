"""export_side.py: run a checkpoint (student or teacher) on host feed folders (DEV sets) and write side files for vins_enc.

    flock ../gpu.lock $PY student/export_side.py --ckpt ckpt/student-S1-v1/best.pt --out student/side/S1v1 [--sets yaw-dev ...] [--float]

Pair (k, k+1) of a feed -> values on frame k (the older frame, where the labels live): side file frame k =
  0 ln z-depth (m)  1 ln sigma (Laplace scale of ln depth)  2,3 flow px (k -> k+1)  4 ln flow sigma (px)  5 P(valid).
Feeds are green-only: the green plane is replicated to R = G = B. Students run as the exported INTEGER network unless --float.
Grid: 15 x 20 (default) cell means of the full-resolution outputs (file format: vins_enc/host_run_enc.cpp).
"""
import argparse, json, os, sys
from pathlib import Path
E = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E)); sys.path.insert(0, str(E / 'student'))
import train_student
train_student.install()
import numpy as np
assert tuple(int(v) for v in np.__version__.split(".")[:2]) >= (2, 3)
import torch
import torch.nn.functional as F
from eval import load_model

FEEDS = Path(f'/tmp/learned-{os.getuid()}/feeds')
DEV = ['yaw-dev', 's3-dev', 's3-forest-dev', 's3-warehouse-dev', 'r3-v7b-dev', 'real2-dev']
GH, GW = 15, 20      # --grid 30x40 for the 40x30 students if needed (4x the disk)


@torch.no_grad()
def run_feed(model, feed, out_path, bs=int(os.environ.get("SIDE_BS", "256")), dev="cuda", GH=15, GW=20):
    n, H, W = [int(v) for v in (feed / 'shape.txt').read_text().split()[:3]]
    cfg = json.loads((feed / 'config.json').read_text())
    g = torch.from_numpy(np.fromfile(feed / 'frames.g8', np.uint8).reshape(n, H, W))
    K = torch.tensor([cfg['fx'], cfg['fy'], cfg['cx'], cfg['cy']], dtype=torch.float32, device=dev)
    side = np.full((n, GH, GW, 6), np.nan, np.float32)
    for a in range(0, n - 1, bs):
        b = min(n - 1, a + bs)
        x = (g[a:b + 1].to(dev).float() / 255.0).unsqueeze(1).expand(-1, 3, -1, -1)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=dev == 'cuda' and not hasattr(model, 'int_mode')):
            o = model(x[:-1], x[1:], K.expand(b - a, 4))
        st = o['status'].float()
        pv = torch.softmax(st, 1)[:, 0:1]
        full = torch.cat([o['depth_log'].float(), o['depth_logsig'].float(), o['flow'].float(), o['flow_logsig'].float(), pv], 1)
        side[a:b] = F.adaptive_avg_pool2d(full, (GH, GW)).permute(0, 2, 3, 1).cpu().numpy()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'wb') as f:
        np.array([0x31434E45, n, GH, GW, 6], np.int32).tofile(f); side.astype(np.float16).tofile(f)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--sets', nargs='+', default=DEV); ap.add_argument('--float', action='store_true'); ap.add_argument('--no-ema', action='store_true')
    ap.add_argument('--grid', default='15x20'); ap.add_argument('--device', default='cuda'); ap.add_argument('--threads', type=int, default=8)
    a = ap.parse_args()
    GH, GW = [int(v) for v in a.grid.split('x')]
    assert all(s.endswith('-dev') for s in a.sets), 'dev splits only'
    torch.set_num_threads(a.threads)
    model, cfg, ck = load_model(a.ckpt, device=a.device, use_ema=not a.no_ema)
    if hasattr(model, 'int_mode'):
        model.int_mode = not a.float
    print(f"[export] {a.ckpt} step {ck.get('step')} {'integer network' if getattr(model, 'int_mode', False) else 'float'}", flush=True)
    for s in a.sets:
        for d in sorted((FEEDS / s).iterdir()):
            if (d / 'frames.g8').exists():
                run_feed(model, d, Path(a.out) / s / (d.name + '.bin'), dev=a.device, GH=GH, GW=GW)
        print(f'[export] {s} done', flush=True)
