"""export_wasm.py --ckpt ckpt/student-S1-v1/best.pt [--feed FEED_DIR] [--plain] : trained student -> integer weights -> wasm.

Builds the network with quant/netgen.py + kernel (relaxed SIMD by default, --plain: baseline SIMD only), then in the official sandbox:
bit-exactness of every layer against the PyTorch integer reference on real consecutive frames of a dev feed, fuel per evaluation,
worst slice for K = 2, 4, 8, `viobench check`. Also checks that the model's own integer path (the one used for all reported
accuracy numbers, models.StudentPairNet.trunk_int) equals that reference. Output: build/<name>/net.wasm, build/net_<name>.json.
"""
import argparse, os, sys
from pathlib import Path
E = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E)); sys.path.insert(0, str(E / 'student')); sys.path.insert(0, str(E / 'student' / 'fuel')); sys.path.insert(0, str(E / 'student' / 'quant'))
import train_student
train_student.install()
import numpy as np
import torch
from eval import load_model
import models, netgen, netbench

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); ap.add_argument('--plain', action='store_true')
    ap.add_argument('--feed', default=f'/tmp/learned-{os.getuid()}/feeds/s3-dev'); ap.add_argument('--pairs', type=int, default=8)
    a = ap.parse_args()
    model, cfg, ck = load_model(a.ckpt, device='cpu')
    W = models.export_weights(model); spec = model.spec
    feed = Path(a.feed)
    if not (feed / 'frames.g8').exists(): feed = sorted(d for d in feed.iterdir() if (d / 'frames.g8').exists())[0]
    g = np.fromfile(feed / 'frames.g8', np.uint8, count=240 * 320 * 400).reshape(-1, 240, 320)[::40][:a.pairs + 1]
    frames = [np.repeat(f[:, :, None], 3, 2) for f in g]
    if len(frames) < 2:
        raise ValueError('export verification requires at least two input frames')
    # the model's integer path == netgen.run_ref on these frames
    worst = 0
    for i in range(1, len(frames)):
        t = lambda f: torch.from_numpy(f).permute(2, 0, 1)[None].float() / 255.0
        T = model.trunk_int(model.image(t(frames[i])), model.image(t(frames[i - 1])), W)['_int']
        R = netgen.run_ref(spec, W, frames[i], frames[i - 1])
        worst = max(worst, max(int((T[l['name']].long() - R[l['name']]).abs().max()) for l in spec['layers']))
    print(f"{cfg.name} checkpoint step {ck.get('step')}: model integer path vs netgen reference on {len(frames) - 1} real frame pairs: max diff {worst}")
    if worst != 0:
        raise RuntimeError(f'model integer path disagrees with export reference: max difference {worst}')
    spec2, W2, items, wasm = netbench.build(None, None, a.plain, spec=spec, W=W, tag=cfg.name)
    out = netbench.bench(spec, W, items, wasm, a.plain, frames=frames, tag=cfg.name)
    print(f"wasm: {wasm}  exact {out['exact']}  fuel {out['fuel_full']:,}  check {out['check_ok']}")
    if not out['exact'] or not out['check_ok']:
        raise RuntimeError('exported wasm failed integer equivalence or viobench check')
