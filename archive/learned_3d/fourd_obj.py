"""SAM 3D Objects (single image) / 4DAnything (video) -> static MESH asset for our renderer.
Tested 2026-12-03 (SAM 3D: forklift, pallet jack, drum, rock; 4DAnything: 2 / 8 / 16 frames). Weights: SAM 3D workspace in
4d/ckpt/sam3d/checkpoints (hash-verified, bf16 generators), 4DAnything via fourd_fetch.py. Recolour the output with
sam3d_gscolor.py (mesh-decoder vertex colours are dull) before l3d_to_glb.py. Results: SCENE_REALISM.md.

    PY=/var/tmp/realism-94445/4d/venv/bin/python
    $PY fourd_obj.py OUT.npz --image IN_RGBA.png                      # SAM 3D Objects, one image (alpha = mask)
    $PY fourd_obj.py OUT.npz --frames DIR_WITH_RGBA_PNGS --max-frames 8 --4d   # 4DAnything, F frames of one object
Options: --steps N (flow steps, default from pipeline.yaml), --seed, --canonical K (frame whose shape becomes the asset),
--fp32 (keep backbones in fp32; default casts the two flow backbones to bf16 to fit the shared 16 GB GPU).
Output: NPZ (v, f, c [0..1 sRGB per vertex], img) like l3d_trellis.py -> convert with l3d_to_glb.py (Blender: decimate,
UV, bake vertex colours, GLB).

How it runs: VideoTo4DPipeline (4DAnything) without pointmaps (pointmap tokens force-dropped, layout rotation-only:
we only need object-space geometry). With F = 1 and no 4D overlays the video backbones are the SAM 3D backbones
loaded 1:1, i.e. plain SAM 3D Objects without the MoGe pointmap. Memory: the stock from_pretrained keeps the original
SAM 3D backbones AND builds the video copies on the GPU; here the originals are dropped first, video backbones are built
on the CPU, then moved; between stages unused models are parked on the CPU.
"""
import sam3d_env  # noqa: F401  (paths, env vars, stubs) -- must be first
import os, sys, json, time, argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image

os.environ.setdefault('TORCH_HOME', str(Path(sam3d_env.A4D) / 'torchhub'))   # DINOv2 hub code (no weights: pretrained=False)
os.environ.setdefault('XFORMERS_DISABLED', '1')
_tl = torch.load
def _safe_load(*a, **kw):                                                     # never unpickle code from checkpoint files
    kw['weights_only'] = True
    return _tl(*a, **kw)
torch.load = _safe_load

CK = Path(sam3d_env.A4D) / 'ckpt'
WS = CK / 'sam3d' / 'checkpoints'          # workspace_dir = folder of pipeline.yaml
SRC = Path(sam3d_env.A4D) / 'src_4da'


def load_rgba(p):
    a = np.array(Image.open(p).convert('RGBA'))
    return a[..., :3], (a[..., 3] > 127).astype(np.uint8) * 255


def _patch_dino(y):
    """Dino(...) -> torch.hub dinov2 with pretrained=False (avoids a 1.2 GB download; weights are in the generator ckpt)."""
    t = y.read_text()
    if 'pretrained: false' in t:
        return
    import re
    t = re.sub(r'(\n(\s*)dino_model: dinov2_vitl14_reg\n)', r'\1\2backbone_kwargs:\n\2  pretrained: false\n', t)
    y.with_suffix('.yaml.orig').write_bytes(y.read_bytes()) if not y.with_suffix('.yaml.orig').exists() else None
    y.write_text(t)


def build(four, bf16):
    from omegaconf import OmegaConf
    from hydra.utils import instantiate
    from anything4d.pipeline import video_to_4d as v4
    from anything4d.model.build import build_model, partial_warm_start
    cfgs = {}
    for k in ('ss', 'slat'):
        c = json.loads((SRC / 'anything4d' / 'configs' / f'backbone_{k}.json').read_text())
        c['model']['base_yaml'] = str(WS / Path(c['model']['base_yaml']).name)
        cfgs[k] = (c['model'], str(WS / Path(c['warm_start_ckpt']).name))
    cfg = OmegaConf.load(WS / ('pipeline_objscale.yaml' if (WS / 'pipeline_objscale.yaml').exists() else 'pipeline.yaml'))
    cfg.workspace_dir = str(WS); cfg.compile_model = False; cfg.device = 'cpu'     # build on the CPU, move per stage
    cfg.slat_decoder_gs_4_config_path = None; cfg.slat_decoder_gs_4_ckpt_path = None
    if not (WS / cfg.slat_decoder_mesh_ckpt_path).exists():
        cfg.slat_decoder_mesh_ckpt_path = 'slat_decoder_mesh.pt'
    for y in ('ss_generator.yaml', 'slat_generator.yaml'):                    # DINOv2 weights come from the generator ckpts
        _patch_dino(WS / y)
    cfg._target_ = 'anything4d.pipeline.video_to_4d.VideoTo4DPipeline'
    cfg.dtype = 'bfloat16'; cfg.shape_model_dtype = 'bfloat16'
    cfg.pop('depth_model', None); cfg.pop('clip_pointmap_beyond_scale', None)
    cfg.ss_preprocessor = cfg.slat_preprocessor
    if 'rendering_engine' in cfg:
        cfg.rendering_engine = 'pytorch3d'
    pipe = instantiate(cfg, _recursive_=True)
    pipe.device = torch.device('cuda')
    pipe.use_pointmap = False
    for key, name in (('ss', 'ss_generator'), ('slat', 'slat_generator')):
        pipe.models[name].reverse_fn.backbone = None             # free the original backbone before building the video copy
        torch.cuda.empty_cache()
        mcfg, warm = cfgs[key]
        m = build_model(mcfg).eval()                               # on CPU
        partial_warm_start(m, warm)
        if four:
            v4._overlay_ckpt(m, str(CK / '4danything' / f'{key}.pt'), tag=key)
        if bf16:
            m = m.to(torch.bfloat16)
        pipe.models[name].reverse_fn.backbone = m
    for emb in pipe.condition_embedders.values():
        if emb is not None and hasattr(emb, 'force_drop_modalities'):
            emb.force_drop_modalities = ['pointmap', 'rgb_pointmap']
    v4._share_noise_across_frames(pipe.models['ss_generator'], {'shape': True, 'layout': True})
    v4._share_noise_across_frames(pipe.models['slat_generator'], {'shape': True, 'layout': True})
    return pipe


def park(pipe, keep):
    """Move every model not in `keep` to the CPU (shared GPU)."""
    for name, m in list(pipe.models.items()) + [(f'emb:{k}', e) for k, e in pipe.condition_embedders.items()]:
        if m is None or not hasattr(m, 'to'):
            continue
        m.to('cuda' if any(name.startswith(k) for k in keep) else 'cpu')
    torch.cuda.empty_cache()


@torch.no_grad()
def run(a):
    if a.image:
        imgs, msks = zip(*[load_rgba(a.image)]); names = [a.image]
    else:
        names = sorted(str(p) for p in Path(a.frames).glob('*.png'))
        if a.max_frames and len(names) > a.max_frames:                       # evenly spaced subset
            names = [names[i] for i in np.linspace(0, len(names) - 1, a.max_frames).round().astype(int)]
        imgs, msks = zip(*[load_rgba(p) for p in names])
    F = len(imgs)
    t0 = time.time(); torch.cuda.reset_peak_memory_stats()
    cache = Path(str(a.out) + '.slat.npz')                                    # resumable: sampling result cached
    from sam3d_objects.model.backbone.tdfy_dit.modules import sparse as sp
    k = min(a.canonical, F - 1)
    pipe = build(a.four, not a.fp32)
    t1 = time.time()
    with pipe.device:
        if cache.exists():
            z = np.load(cache); coords = torch.from_numpy(z['coords']).int().cuda(); feats = torch.from_numpy(z['feats']).float().cuda()
        else:
            ss_in = pipe._batch_inputs(list(imgs), list(msks), pipe.ss_preprocessor)
            sl_in = pipe._batch_inputs(list(imgs), list(msks), pipe.slat_preprocessor)
            torch.manual_seed(a.seed)
            park(pipe, ['ss_', 'emb:ss'])
            ss = pipe.sample_sparse_structure(ss_in, num_frames=F, inference_steps=a.steps)
            park(pipe, ['slat_generator', 'emb:slat'])
            slat = pipe.sample_slat(sl_in, ss['coords'], num_frames=F, inference_steps=a.steps or 25)
            coords, feats = slat.coords, slat.feats.float()
            np.savez_compressed(cache, coords=coords.cpu().numpy(), feats=feats.cpu().numpy(), num_frames=F)
        t2 = time.time()
        park(pipe, ['slat_decoder_mesh'])
        m = coords[:, 0] == k
        c = coords[m].clone(); c[:, 0] = 0
        sub = sp.SparseTensor(coords=c, feats=feats[m])
        mesh = pipe.models['slat_decoder_mesh'](sub)[0]
    v = mesh.vertices.float().cpu().numpy(); f = mesh.faces.cpu().numpy()
    col = (mesh.vertex_attrs[:, :3].float().clamp(0, 1).cpu().numpy() if getattr(mesh, 'vertex_attrs', None) is not None
           else np.full_like(v, 0.5))
    im = np.array(Image.fromarray(np.asarray(imgs[k])).resize((256, 256)))
    np.savez_compressed(a.out, v=v, f=f, c=col, img=im)
    info = dict(model='4DAnything' if a.four else 'SAM3D', frames=F, canonical=k, inputs=names[:3] + (['...'] if F > 3 else []),
                voxels_per_frame=int(m.sum()), verts=len(v), faces=len(f), t_load=round(t1 - t0, 1), t_sample=round(t2 - t1, 1), t_mesh=round(time.time() - t2, 1),
                peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), bf16=not a.fp32, seed=a.seed)
    Path(str(a.out) + '.json').write_text(json.dumps(info))
    print('FOURD', json.dumps(info), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('out')
    ap.add_argument('--image'); ap.add_argument('--frames'); ap.add_argument('--max-frames', type=int, default=8)
    ap.add_argument('--4d', dest='four', action='store_true'); ap.add_argument('--fp32', action='store_true')
    ap.add_argument('--steps', type=int, default=None); ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--canonical', type=int, default=0)
    a = ap.parse_args()
    if bool(a.image) == bool(a.frames):
        sys.exit('give exactly one of --image / --frames')
    if a.four and not a.frames:
        sys.exit('--4d needs --frames')
    run(a)
