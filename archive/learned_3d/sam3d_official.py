"""Replace the mirror-sourced SAM 3D Objects workspace files with the official ones (facebook/sam-3d-objects, access granted
2026-12-03). Resumable: a file is done when its marker <name>.official exists.
    HF_HOME=/var/tmp/realism-94445/hf /var/tmp/realism-94445/4d/venv/bin/python -I sam3d_official.py
Per checkpoint: delete the mirror copy, hf_hub_download the official file, check sha256 against the Hub LFS sha256 and
official_sam3d.json, convert files > 1 GB to bf16 (torch.load weights_only=True; same cast as before), replace in place.
Yamls: download official, compare with the workspace copies (generator yamls against *.yaml.orig, since the workspace copies
carry the local `backbone_kwargs: {pretrained: false}` patch); report differences, keep the patched copies.
"""
import os, sys, json, hashlib, shutil
from pathlib import Path
import torch
from huggingface_hub import hf_hub_download, HfApi

REPO = 'facebook/sam-3d-objects'
WS = Path('/var/tmp/realism-94445/4d/ckpt/sam3d/checkpoints')
DL = Path('/var/tmp/realism-94445/4d/ckpt/_official_dl')
OFF = json.load(open('/var/tmp/realism-94445/4d/official_sam3d.json'))['files']
BINS = ['ss_generator.ckpt', 'slat_generator.ckpt', 'ss_decoder.ckpt', 'slat_decoder_mesh.pt', 'slat_decoder_gs.ckpt']
YAMLS = ['pipeline.yaml', 'ss_generator.yaml', 'slat_generator.yaml', 'ss_decoder.yaml', 'slat_decoder_mesh.yaml', 'slat_decoder_gs.yaml']


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def cast(o):
    if isinstance(o, torch.Tensor):
        return o.to(torch.bfloat16) if o.is_floating_point() else o
    if isinstance(o, dict):
        return {k: cast(v) for k, v in o.items()}
    return o


hub = {s.rfilename: s for s in HfApi().model_info(REPO, files_metadata=True).siblings}
DL.mkdir(parents=True, exist_ok=True)
for name in BINS:
    out = WS / name; mark = WS / (name + '.official')
    if mark.exists():
        print('done', name, flush=True); continue
    fn = 'checkpoints/' + name
    want = hub[fn].lfs.sha256 if hub[fn].lfs else None
    ref = OFF.get(fn, {}).get('sha256')
    assert want and (ref is None or ref == want), (name, want, ref)
    if out.exists():
        out.unlink(); (WS / (name + '.bf16')).unlink(missing_ok=True)
        print('deleted mirror copy', name, flush=True)
    p = Path(hf_hub_download(REPO, fn, local_dir=str(DL)))
    got = sha256(p)
    assert got == want, f'sha256 mismatch {name}: {got} != {want}'
    print('official', name, f'{p.stat().st_size / 1e9:.2f} GB sha256 ok {got[:12]}', flush=True)
    if p.stat().st_size > 1e9:
        ck = torch.load(p, map_location='cpu', mmap=True, weights_only=True)
        keep = {k: v for k, v in ck.items() if k in ('state_dict', 'model', 'args')} if isinstance(ck, dict) and ('state_dict' in ck or 'model' in ck) else ck
        tmp = out.with_name(name + '.tmp'); torch.save(cast(keep), tmp); del ck, keep
        os.replace(tmp, out); p.unlink(); (WS / (name + '.bf16')).write_text('bf16\n')
        print('converted to bf16', name, f'{out.stat().st_size / 1e9:.2f} GB', flush=True)
    else:
        os.replace(p, out)
    mark.write_text(f'{REPO} {fn} sha256 {got}\n')
for name in YAMLS:
    p = Path(hf_hub_download(REPO, 'checkpoints/' + name, local_dir=str(DL)))
    local = WS / (name + '.orig') if (WS / (name + '.orig')).exists() else WS / name
    print('yaml', name, 'identical to workspace copy' if p.read_bytes() == local.read_bytes() else 'DIFFERS from workspace copy', flush=True)
shutil.rmtree(DL, ignore_errors=True)
print('ALL DONE; free', f'{shutil.disk_usage(WS).free / 1e9:.1f} GB', flush=True)
