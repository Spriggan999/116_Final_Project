"""Selective, resumable download of the SAM 3D Objects workspace (+ optional 4DAnything weights), large checkpoints
converted to bf16 in place so the whole workspace fits the disk budget.
    HF_HOME=/var/tmp/realism-94445/hf python3 sam3d_fetch.py [--4d] [--dry]
python3 = system Python 3.12 with ~/.local huggingface_hub (torch is taken from the 4d venv via subprocess for conversion).
Status 2026-12-03: facebook/sam-3d-objects is gated and the account's request is still "awaiting a review" -> every
checkpoint download fails with 403 (only LICENSE/README are public). Run this once access is granted.

Plan (sizes from the Hub, fp32):
  SAM 3D: *.yaml (tiny), ss_generator.ckpt 6.69 GB -> bf16 ~3.3 GB, slat_generator.ckpt 4.91 GB -> ~2.5 GB,
          ss_decoder.ckpt 0.15, slat_decoder_mesh.pt 0.36 (the .ckpt twin is skipped unless the yaml names it),
          slat_decoder_gs.ckpt 0.17 (4DAnything's 4D decoder is built on it). Skipped: slat_decoder_gs_4, ss/slat_encoder, doc/.
  4DAnything (--4d): ss.pt 3.86 GB -> ~1.9, slat.pt 2.40 -> ~1.2, decoder.pt 0.85 (kept fp32: small).
  Peak disk = one fp32 file + its bf16 copy (~10 GB for ss_generator); final ~6.5 GB (SAM 3D) + ~4 GB (4DAnything).
Destination: /var/tmp/realism-94445/4d/ckpt/sam3d (workspace dir = pipeline.yaml + checkpoints, as the code expects) and
/var/tmp/realism-94445/4d/ckpt/4danything. A file is converted once (marker file <name>.bf16).
"""
import os, sys, re, shutil, argparse, subprocess
from pathlib import Path

sys.path.insert(0, '/home/cc/eecs116/fa26/class/eecs116-aaq/.local/lib/python3.12/site-packages')
os.environ.setdefault('HF_HOME', '/var/tmp/realism-94445/hf')
from huggingface_hub import hf_hub_download, HfApi

ROOT = Path('/var/tmp/realism-94445/4d/ckpt')
VENV_PY = '/var/tmp/realism-94445/4d/venv/bin/python'
BF16_MIN = 1e9            # convert files larger than this to bf16
CONVERT = r'''
import sys, torch
src, dst = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location='cpu', mmap=True, weights_only=False)
def cast(o):
    if isinstance(o, torch.Tensor):
        return o.to(torch.bfloat16) if o.is_floating_point() else o
    if isinstance(o, dict):
        return {k: cast(v) for k, v in o.items()}
    return o
keep = {k: v for k, v in ck.items() if k in ('state_dict', 'model', 'args')} if isinstance(ck, dict) and ('state_dict' in ck or 'model' in ck) else ck
torch.save(cast(keep), dst)
print('converted', src, '->', dst)
'''


def free_gb(p):
    return shutil.disk_usage(p).free / 1e9


def fetch(repo, fn, dest, convert):
    out = dest / Path(fn).name
    if out.exists() and (not convert or out.with_name(out.name + '.bf16').exists()):
        print('have', out); return out
    size = next((s.size for s in HfApi().model_info(repo, files_metadata=True).siblings if s.rfilename == fn), 0) or 0
    need = size * (1.5 if convert else 1.0) / 1e9 + 2.0
    if free_gb(dest) < need:
        sys.exit(f'not enough disk for {fn}: need ~{need:.1f} GB, free {free_gb(dest):.1f} GB')
    p = Path(hf_hub_download(repo, fn, local_dir=str(dest / '_dl')))
    if convert:
        tmp = out.with_name(out.name + '.tmp')
        subprocess.run([VENV_PY, '-c', CONVERT, str(p), str(tmp)], check=True)
        os.replace(tmp, out); p.unlink(); out.with_name(out.name + '.bf16').write_text('bf16\n')
    else:
        os.replace(p, out)
    shutil.rmtree(dest / '_dl' / '.cache', ignore_errors=True)
    print('got', out, f'{out.stat().st_size / 1e9:.2f} GB')
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--4d', dest='four', action='store_true'); ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    ws = ROOT / 'sam3d'; ws.mkdir(parents=True, exist_ok=True)
    api = HfApi(); files = {s.rfilename: s.size for s in api.model_info('facebook/sam-3d-objects', files_metadata=True).siblings}
    yamls = [f for f in files if f.startswith('checkpoints/') and f.endswith('.yaml')]
    if a.dry:
        print('would fetch', yamls); return
    for f in yamls:
        fetch('facebook/sam-3d-objects', f, ws, False)
    text = '\n'.join((ws / Path(f).name).read_text() for f in yamls)
    named = set(re.findall(r'([A-Za-z0-9_]+\.(?:ckpt|pt|safetensors))', text))
    want = [f for f in files if f.startswith('checkpoints/') and Path(f).name in named]
    want += [f for f in ('checkpoints/slat_decoder_gs.ckpt',) if f in files and f not in want]
    print('checkpoints named by the yamls:', sorted(Path(f).name for f in want))
    for f in sorted(want, key=lambda f: files[f] or 0):
        fetch('facebook/sam-3d-objects', f, ws, (files[f] or 0) > BF16_MIN)
    # object-scale workspace (4DAnything inference): same files, scene scale off
    oc = ws / 'pipeline_objscale.yaml'
    oc.write_text((ws / 'pipeline.yaml').read_text().replace('use_scene_scale: true', 'use_scene_scale: false'))
    if a.four:
        d4 = ROOT / '4danything'; d4.mkdir(parents=True, exist_ok=True)
        for f in ('decoder.pt', 'slat.pt', 'ss.pt'):
            fetch('ncc2/4DAnything', f, d4, f != 'decoder.pt')
    print('free disk', f'{free_gb(ROOT):.1f} GB')


if __name__ == '__main__':
    main()
