"""Recolour a SAM 3D / 4DAnything mesh NPZ from the model's own Gaussian decoder (no rasterizer needed).
SAM 3D's mesh-decoder vertex colours are dull / tinted; the official texture path bakes renders of the Gaussians
(needs gsplat / nvdiffrast, unavailable here). Instead: decode the cached SLat (fourd_obj.py writes OUT.npz.slat.npz)
with slat_decoder_gs (32 Gaussians per voxel), take each Gaussian's DC colour (0.5 + C0 * f_dc), and give every mesh
vertex the opacity- and distance-weighted mean colour of its k nearest Gaussians.
    PY=/var/tmp/realism-94445/4d/venv/bin/python
    $PY sam3d_gscolor.py MESH.npz OUT.npz [--k 8] [--frame 0]
"""
import sam3d_env  # noqa: F401
import argparse, json
from pathlib import Path
import numpy as np
import torch

_tl = torch.load
torch.load = lambda *a, **kw: _tl(*a, **{**kw, 'weights_only': True})
WS = Path(sam3d_env.A4D) / 'ckpt' / 'sam3d' / 'checkpoints'
C0 = 0.28209479177387814


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('mesh'); ap.add_argument('out'); ap.add_argument('--k', type=int, default=8)
    ap.add_argument('--frame', type=int, default=0)
    a = ap.parse_args()
    from omegaconf import OmegaConf
    from hydra.utils import instantiate
    from scipy.spatial import cKDTree
    from sam3d_objects.model.backbone.tdfy_dit.modules import sparse as sp
    cfg = OmegaConf.load(WS / 'slat_decoder_gs.yaml'); cfg.pop('pretrained_ckpt_path', None)
    dec = instantiate(cfg); dec.load_state_dict(torch.load(WS / 'slat_decoder_gs.ckpt', map_location='cpu'), strict=True)
    dec = dec.cuda().eval()
    z = np.load(a.mesh + '.slat.npz'); co = z['coords']; m = co[:, 0] == a.frame
    c = torch.from_numpy(co[m]).int().cuda(); c[:, 0] = 0
    g = dec(sp.SparseTensor(coords=c, feats=torch.from_numpy(z['feats'][m]).float().cuda()))[0]
    xyz = g.get_xyz.float().cpu().numpy()
    rgb = np.clip(0.5 + C0 * g._features_dc.float().reshape(len(xyz), -1)[:, :3].cpu().numpy(), 0, 1)
    op = g.get_opacity.float().reshape(-1).cpu().numpy()
    keep = op > 0.05; xyz, rgb, op = xyz[keep], rgb[keep], op[keep]
    d = np.load(a.mesh); v = d['v']
    dist, idx = cKDTree(xyz).query(v, k=a.k)
    w = op[idx] / (dist + 1e-3); w /= w.sum(1, keepdims=True)
    col = (rgb[idx] * w[..., None]).sum(1)
    out = {k: d[k] for k in d.files}; out['c'] = col.astype(np.float32); out['c_mesh'] = d['c']
    np.savez_compressed(a.out, **out)
    info = dict(gaussians=int(len(xyz)), mesh_bbox=[v.min(0).round(3).tolist(), v.max(0).round(3).tolist()],
                gs_bbox=[xyz.min(0).round(3).tolist(), xyz.max(0).round(3).tolist()], median_dist=float(np.median(dist[:, 0])),
                col_pct=np.percentile(col, [5, 50, 95], 0).round(2).tolist())
    print('GSCOLOR', json.dumps(info), flush=True)


if __name__ == '__main__':
    main()
