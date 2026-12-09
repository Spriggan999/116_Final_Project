"""Run Depth Anything 3 (DA3-LARGE-1.1 poses + DA3METRIC-LARGE metric scale) on episode zips, in overlapping chunks.
Caches raw per-chunk outputs to OUT/<episode>__<tag>.npz (skips done ones). Chaining/eval is in da3_eval.py.
    venv/bin/python da3_run.py EP.zip ... [--stride 5] [--chunk 64] [--overlap 16] [--out DIR]"""
import argparse, sys, time, types, os
from pathlib import Path
import numpy as np

os.environ.setdefault('HF_HOME', '/var/tmp/realism-94445/da3/hf')
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
# export-only dependencies we do not install
for m in ['moviepy', 'moviepy.editor', 'open3d', 'gsplat', 'pycolmap', 'evo', 'evo.core', 'evo.core.trajectory']:
    sys.modules.setdefault(m, types.ModuleType(m))
sys.modules['evo.core.trajectory'].PosePath3D = object  # only used when aligning to input extrinsics (not here)
# minimal torchvision.transforms stand-in (torch 2.15 has no matching torchvision wheel here)
import torch
tv = types.ModuleType('torchvision'); T = types.ModuleType('torchvision.transforms')
class Normalize:
    def __init__(self, mean, std): self.m = torch.tensor(mean)[:, None, None]; self.s = torch.tensor(std)[:, None, None]
    def __call__(self, x): return (x - self.m.to(x)) / self.s.to(x)
class ToTensor:
    def __call__(self, img): return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()
class CenterCrop:
    def __init__(self, size): self.h, self.w = size
    def __call__(self, x):
        H, W = x.shape[-2:]; t = (H - self.h) // 2; l = (W - self.w) // 2
        return x[..., t:t + self.h, l:l + self.w]
T.Normalize, T.ToTensor, T.CenterCrop = Normalize, ToTensor, CenterCrop
tv.transforms = T; sys.modules['torchvision'] = tv; sys.modules['torchvision.transforms'] = T

from depth_anything_3.api import DepthAnything3
from viobench.tools.datasets.storage import read_episode

POSE_MODEL = 'depth-anything/DA3-LARGE-1.1'
METRIC_MODEL = 'depth-anything/DA3METRIC-LARGE'


def chunks(n, size, overlap):
    if n <= size:
        return [(0, n)]
    out, s = [], 0
    while True:
        e = min(s + size, n)
        out.append((e - size, e) if e - s < size else (s, e))
        if e == n:
            return out
        s = e - overlap


def ls_scale(metric, rel, conf, sky):
    m = (conf >= np.median(conf)) & (sky < 0.3) & (metric > 1e-2) & (rel > 1e-3)
    if m.sum() < 100:
        m = (metric > 1e-2) & (rel > 1e-3)
    a, b = metric[m].astype(np.float64), rel[m].astype(np.float64)
    return float(a @ b / max(b @ b, 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('episodes', nargs='+')
    ap.add_argument('--stride', type=int, default=5)
    ap.add_argument('--chunk', type=int, default=64)
    ap.add_argument('--overlap', type=int, default=16)
    ap.add_argument('--res', type=int, default=504)
    ap.add_argument('--anchors', type=int, default=0, help='append N evenly spaced frames of the whole flight to every chunk')
    ap.add_argument('--out', default='/var/tmp/realism-94445/da3/out')
    a = ap.parse_args()
    tag = f's{a.stride}_c{a.chunk}_o{a.overlap}_r{a.res}' + (f'_a{a.anchors}' if a.anchors else '')
    todo = [e for e in a.episodes if not Path(a.out, f'{Path(e).stem}__{tag}.npz').exists()]
    if not todo:
        return
    dev = 'cuda'
    pose_model = DepthAnything3.from_pretrained(POSE_MODEL).to(dev).eval()
    metric_model = DepthAnything3.from_pretrained(METRIC_MODEL).eval()   # kept on the CPU between uses (shared GPU)
    for path in todo:
        ep = read_episode(path)
        cam = ep.config['camera']
        idx = np.arange(0, ep.num_frames, a.stride)
        imgs = []
        for i in idx:
            f = ep.frames[i]
            imgs.append(np.repeat(f[:, :, None], 3, 2) if f.ndim == 2 else f)
        H, W = imgs[0].shape[:2]
        K = np.array([[cam['fx'], 0, cam['cx']], [0, cam['fy'], cam['cy']], [0, 0, 1.0]])
        anc = np.round(np.linspace(0, len(idx) - 1, a.anchors)).astype(int) if a.anchors else np.zeros(0, int)
        rec = dict(dsmall=[], csmall=[], msmall=[], idx=idx, t=ep.frame_times[idx], chunks=[], w2c=[], K_pred=[], scale_pred=[], scale_known=[], gpu_s=[])
        peaks = []
        t_total = time.time()
        for (s, e) in chunks(len(idx), a.chunk, a.overlap):
            batch = imgs[s:e] + [imgs[j] for j in anc]
            torch.cuda.synchronize(); t0 = time.time()
            for attempt in range(30):   # the GPU is shared: on OOM wait and retry
                try:
                    torch.cuda.reset_peak_memory_stats()
                    p = pose_model.inference(batch, process_res=a.res)
                    peak_pose = torch.cuda.max_memory_allocated() / 1e9
                    pose_model.cpu(); metric_model.to(dev)
                    qs = [metric_model.inference(batch[k:k + 16], process_res=a.res) for k in range(0, len(batch), 16)]
                    metric_model.cpu(); pose_model.to(dev)
                    break
                except torch.OutOfMemoryError:
                    metric_model.cpu(); torch.cuda.empty_cache(); pose_model.to(dev)
                    print('OOM, waiting 30 s', flush=True); time.sleep(30)
            else:
                raise RuntimeError('GPU busy')
            q = types.SimpleNamespace(depth=np.concatenate([x.depth for x in qs]),
                                      sky=None if qs[0].sky is None else np.concatenate([x.sky for x in qs]))
            peaks.append(max(peak_pose, torch.cuda.max_memory_allocated() / 1e9))
            torch.cuda.synchronize(); dt = time.time() - t0
            ph, pw = p.depth.shape[1:]
            w2c = np.tile(np.eye(4), (len(batch), 1, 1)); w2c[:, :3, :] = p.extrinsics[:, :3, :]
            fpred = (p.intrinsics[:, 0, 0] + p.intrinsics[:, 1, 1]) / 2
            fknown = (K[0, 0] * pw / W + K[1, 1] * ph / H) / 2
            sky = q.sky if q.sky is not None else np.zeros_like(q.depth)
            sp = ls_scale(q.depth * fpred[:, None, None] / 300.0, p.depth, p.conf, sky)
            sk = ls_scale(q.depth * fknown / 300.0, p.depth, p.conf, sky)
            sub = (slice(None), slice(3, None, 6), slice(3, None, 6))   # ~84x63 depth/conf maps for chunk-to-chunk scale
            rec['dsmall'].append(p.depth[sub].astype(np.float16)); rec['csmall'].append(p.conf[sub].astype(np.float16))
            rec['msmall'].append((q.depth[sub] * fknown / 300.0).astype(np.float16))
            rec['chunks'].append((s, e)); rec['w2c'].append(w2c); rec['K_pred'].append(p.intrinsics)
            rec['scale_pred'].append(sp); rec['scale_known'].append(sk); rec['gpu_s'].append(dt)
            print(f'{Path(path).stem} chunk {s}-{e}: {dt:.1f}s  scale(pred K) {sp:.3f} (known K) {sk:.3f}  proc {pw}x{ph}  peak {peaks[-1]:.2f} GB', flush=True)
        rec['wall_s'] = time.time() - t_total
        rec['peak_gpu_gb'] = max(peaks)
        rec['proc_hw'] = (ph, pw)
        out = Path(a.out, f'{Path(path).stem}__{tag}.npz'); tmp = out.with_suffix('.tmp.npz')
        np.savez(tmp, anchors=anc, idx=rec['idx'], t=rec['t'], chunks=np.array(rec['chunks']), w2c=np.concatenate(rec['w2c']),
                 K_pred=np.concatenate(rec['K_pred']), scale_pred=np.array(rec['scale_pred']),
                 scale_known=np.array(rec['scale_known']), gpu_s=np.array(rec['gpu_s']), wall_s=rec['wall_s'],
                 peak_gpu_gb=rec['peak_gpu_gb'], proc_hw=np.array(rec['proc_hw']), K=K, HW=np.array([H, W]), dsmall=np.concatenate(rec['dsmall']),
                 csmall=np.concatenate(rec['csmall']), msmall=np.concatenate(rec['msmall']))
        os.replace(tmp, out)
        print(f'{Path(path).stem}: {len(idx)} frames, {sum(rec["gpu_s"]):.1f}s GPU, {rec["wall_s"]:.1f}s wall, peak {rec["peak_gpu_gb"]:.2f} GB', flush=True)


if __name__ == '__main__':
    main()
