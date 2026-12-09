"""Image -> 3D with Microsoft TRELLIS (MIT; weights microsoft/TRELLIS-image-large, ungated) without its CUDA extensions.
 Runs in myenv (torch 2.15 / CUDA 13, Python 3.14): spconv / xformers are replaced by pure-PyTorch
shims (/var/tmp/realism-94445/l3d/shim: submanifold conv via sorted-key neighbour lookup, varlen attention via padded
SDPA), DINOv2 image features from facebook/dinov2-with-registers-large (Apache-2.0, transformers). Output: the
FlexiCubes mesh of TRELLIS' mesh decoder with per-vertex colours (use_color), as NPZ (v, f, c) for l3d_to_glb.py.
    python l3d_trellis.py IN_RGBA.png OUT.npz [--seed 0] [--steps 25] [--cfg 5]
IN_RGBA: object on a transparent background (alpha = mask).
"""
import os, sys, json, time, types, argparse
from pathlib import Path
import numpy as np

L3D = Path('/var/tmp/realism-94445/l3d')
os.environ.setdefault('ATTN_BACKEND', 'xformers'); os.environ.setdefault('SPARSE_ATTN_BACKEND', 'xformers'); os.environ.setdefault('SPARSE_BACKEND', 'spconv')
sys.path.insert(0, str(L3D / 'shim')); sys.path.insert(0, str(L3D / 'trellis_src'))
for name in ('trellis', 'trellis.pipelines', 'trellis.representations'):            # skip package __init__ files (heavy deps)
    m = types.ModuleType(name); m.__path__ = [str(L3D / 'trellis_src' / Path(*name.split('.')))]; sys.modules[name] = m
import torch
import torch.nn.functional as F
from PIL import Image
from trellis.representations.mesh import MeshExtractResult                         # noqa (cube2mesh)
sys.modules['trellis.representations'].MeshExtractResult = MeshExtractResult
sys.modules['trellis.representations'].Gaussian = object; sys.modules['trellis.representations'].Strivec = object
from trellis import models
from trellis.pipelines import samplers
from trellis.modules import sparse as sp

W = L3D / 'weights' / 'TRELLIS-image-large'
dev = 'cuda'


def preprocess(path):
    im = Image.open(path).convert('RGBA'); a = np.array(im)
    ys, xs = np.where(a[..., 3] > 0.8 * 255)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; s = int(max(x1 - x0, y1 - y0) * 1.2)
    im = im.crop((cx - s // 2, cy - s // 2, cx + s // 2, cy + s // 2)).resize((518, 518), Image.Resampling.LANCZOS)
    o = np.array(im).astype(np.float32) / 255
    return o[..., :3] * o[..., 3:4]


@torch.no_grad()
def encode(img):
    from transformers import AutoModel
    m = AutoModel.from_pretrained(str(L3D / 'weights' / 'dinov2-reg-large'), torch_dtype=torch.float32).to(dev).eval()
    x = torch.from_numpy(img).permute(2, 0, 1)[None].to(dev)
    x = (x - torch.tensor([0.485, 0.456, 0.406], device=dev)[:, None, None]) / torch.tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]
    out = m(pixel_values=x, output_hidden_states=True)
    feats = out.hidden_states[-1]                                                    # pre-norm tokens (cls, 4 reg, patches)
    feats = F.layer_norm(feats, feats.shape[-1:])
    del m; torch.cuda.empty_cache()
    return feats


def run(inp, out, seed=0, steps=25, cfg=5.0, cfg2=None):
    pj = json.loads((W / 'pipeline.json').read_text())['args']
    t0 = time.time()
    img = preprocess(inp)
    cond = encode(img); neg = torch.zeros_like(cond)
    torch.manual_seed(seed)
    # ---- sparse structure
    flow = models.from_pretrained(str(W / pj['models']['sparse_structure_flow_model'])).to(dev).eval()
    sam = getattr(samplers, pj['sparse_structure_sampler']['name'])(**pj['sparse_structure_sampler']['args'])
    prm = dict(pj['sparse_structure_sampler']['params']); prm.update(steps=steps, cfg_strength=cfg)
    noise = torch.randn(1, flow.in_channels, flow.resolution, flow.resolution, flow.resolution, device=dev)
    with torch.no_grad():
        z = sam.sample(flow, noise, cond=cond, neg_cond=neg, **prm, verbose=False).samples
    del flow; torch.cuda.empty_cache()
    dec = models.from_pretrained(str(W / pj['models']['sparse_structure_decoder'])).to(dev).eval()
    with torch.no_grad():
        coords = torch.argwhere(dec(z) > 0)[:, [0, 2, 3, 4]].int()
    del dec; torch.cuda.empty_cache()
    t1 = time.time()
    # ---- structured latent
    flow = models.from_pretrained(str(W / pj['models']['slat_flow_model'])).to(dev).eval()
    sam = getattr(samplers, pj['slat_sampler']['name'])(**pj['slat_sampler']['args'])
    prm = dict(pj['slat_sampler']['params']); prm.update(steps=steps, cfg_strength=cfg if cfg2 is None else cfg2)
    noise = sp.SparseTensor(feats=torch.randn(coords.shape[0], flow.in_channels, device=dev), coords=coords)
    with torch.no_grad():
        slat = sam.sample(flow, noise, cond=cond, neg_cond=neg, **prm, verbose=False).samples
    del flow; torch.cuda.empty_cache()
    std = torch.tensor(pj['slat_normalization']['std'], device=dev)[None]; mean = torch.tensor(pj['slat_normalization']['mean'], device=dev)[None]
    slat = slat * std + mean
    t2 = time.time()
    # ---- mesh
    try:
        md = models.from_pretrained(str(W / pj['models']['slat_decoder_mesh'])).to(dev).eval()
        with torch.no_grad():
            mesh = md(slat)[0]
        mdev = 'cuda'
    except torch.OutOfMemoryError:                                              # shared GPU: decode on the CPU (fp32)
        md = None; torch.cuda.empty_cache()
        md = models.from_pretrained(str(W / pj['models']['slat_decoder_mesh']), use_fp16=False).float().eval()
        torch.set_num_threads(16)
        sl = sp.SparseTensor(feats=slat.feats.float().cpu(), coords=slat.coords.cpu())
        with torch.no_grad():
            mesh = md(sl)[0]
        mdev = 'cpu'
    v = mesh.vertices.float().cpu().numpy(); f = mesh.faces.cpu().numpy()
    c = mesh.vertex_attrs[:, :3].float().clamp(0, 1).cpu().numpy() if mesh.vertex_attrs is not None else np.full_like(v, 0.5)
    np.savez_compressed(out, v=v, f=f, c=c, img=(img * 255).astype(np.uint8))
    info = dict(input=str(inp), voxels=int(coords.shape[0]), verts=len(v), faces=len(f), t_ss=round(t1 - t0, 1), t_slat=round(t2 - t1, 1),
                t_mesh=round(time.time() - t2, 1), peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), seed=seed, mesh_device=mdev)
    Path(str(out) + '.json').write_text(json.dumps(info))
    print('TRELLIS', json.dumps(info), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('inp'); ap.add_argument('out'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=25); ap.add_argument('--cfg', type=float, default=5.0)
    a = ap.parse_args()
    run(a.inp, a.out, a.seed, a.steps, a.cfg)
