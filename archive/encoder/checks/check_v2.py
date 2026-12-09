"""CPU checks for the teacher v2 additions (epipolar direction, depth scale + temporal consistency terms). Owner: encteacher.
    $PY checks/check_v2.py
"""
import sys, math
from pathlib import Path
ROOT = Path('/var/tmp/realism-94445/enc')
sys.path.insert(0, str(ROOT))
import lib  # noqa: F401
import torch
from lib.config import load_config
from lib.synth import synth_batch
from lib.model import epipolar_dir, _so3_exp, build_model
from lib.losses import depth_tc_residual, per_image_mean, MultiTaskLoss, compute_losses
from lib.metrics import Evaluator


def main():
    torch.manual_seed(0)
    torch.set_num_threads(4)
    # 1) epipolar oracle: exact correspondences -> exact direction (up to sign)
    B, N = 4, 300
    R = _so3_exp(torch.randn(B, 3) * 0.05)
    tp = torch.randn(B, 3) * 0.1
    x1, y1 = torch.rand(B, N) - 0.5, torch.rand(B, N) - 0.5
    z = torch.rand(B, N) * 8 + 1
    X2 = torch.einsum('bij,bnj->bni', R, torch.stack([x1 * z, y1 * z, z], -1)) + tp.unsqueeze(1)
    x2, y2 = X2[..., 0] / X2[..., 2], X2[..., 1] / X2[..., 2]
    t, feat = epipolar_dir(R, x1, y1, x2, y2, torch.ones(B, N))
    true = torch.nn.functional.normalize(-torch.einsum('bji,bj->bi', R, tp), dim=1)
    err = torch.rad2deg(torch.acos((t * true).sum(1).abs().clamp(max=1)))
    assert err.max() < 1e-3, err
    assert torch.isfinite(feat).all()
    print('epipolar oracle max err deg', float(err.max()))
    # 2) depth_tc_residual on a fronto-parallel plane z = D, pure forward motion: frame-2 depth = D - tz everywhere
    cfg = load_config(None, ['data.kind=synth', 'data.height=48', 'data.width=64', 'data.batch_size=2', 'train.amp=false'])
    b = synth_batch(2, 48, 64, seed=1, with_real=False)
    D, tz = 4.0, 0.3
    b['depth'] = torch.full_like(b['depth'], D)
    b['R'] = torch.eye(3).expand(2, 3, 3).clone()
    b['t'] = torch.tensor([[0, 0, tz], [0, 0, tz]], dtype=torch.float32)
    b['flow'] = torch.zeros_like(b['flow']); b['status'] = torch.zeros_like(b['status'])
    for k in ('flow', 'status', 'pose', 'depth'):
        b['avail'][k] = torch.ones(2, dtype=torch.bool)
    out = {'depth_log': torch.full_like(b['depth'], math.log(D)), 'depth_log2': torch.full_like(b['depth'], math.log(D - tz))}
    e, m = depth_tc_residual(b, out, cfg)
    bi, ok = per_image_mean(e, m)
    assert ok.all() and bi.abs().max() < 1e-5, bi
    out['depth_log2'] = out['depth_log2'] + 0.3
    bi, _ = per_image_mean(*depth_tc_residual(b, out, cfg))
    assert (bi + 0.3).abs().max() < 1e-5, bi
    print('tc residual plane oracle OK')
    # 3) full v2 model on synthetic data: finite loss, gradients reach the new gate, metrics present
    cfg = load_config(None, ['data.kind=synth', 'data.height=64', 'data.width=96', 'data.batch_size=2', 'train.amp=false',
                             'encoder.dims=[16,32,64,128]', 'encoder.depths=[1,1,1,1]', 'model.decode_frame2=true',
                             'model.pose_epi=true', 'model.fine=true', 'loss.w.depth_scale=1.0', 'loss.w.depth_tc=1.0'])
    model = build_model(cfg)
    crit = MultiTaskLoss(cfg)
    b = synth_batch(2, 64, 96, seed=2, with_real=False)
    out = model(b['img1'], b['img2'], b['K'])
    assert 'depth_log2' in out
    total, terms = compute_losses(b, out, cfg, crit)
    assert torch.isfinite(total), terms
    assert 'depth_scale_abs' in terms and 'depth_tc_abs' in terms, sorted(terms)
    total.backward()
    g = model.neck.epi_gate.weight.grad
    assert g is not None and torch.isfinite(g).all(), g
    ev = Evaluator(cfg)
    with torch.no_grad():
        ev.update(b, model(b['img1'], b['img2'], b['K']))
    res = ev.compute()
    assert any(k.endswith('depth_bias_abs') for k in res) and any(k.endswith('depth_tc_abs') for k in res), [k for k in res if 'depth' in k]
    print('v2 model OK: loss', float(total), 'scale', float(terms['depth_scale_abs']), 'tc', float(terms['depth_tc_abs']))
    # 4) v1 checkpoint still loads under the edited code
    ck = torch.load(ROOT / 'ckpt/teacher-s-v1/best.pt', map_location='cpu', weights_only=True)
    from lib.config import to_ad
    c1 = to_ad(ck['cfg']); c1.encoder.pretrained = None
    m1 = build_model(c1); m1.load_state_dict(ck['ema'])
    print('v1 checkpoint loads (step', ck['step'], ')')
    print('ALL PASS')


if __name__ == '__main__':
    main()
