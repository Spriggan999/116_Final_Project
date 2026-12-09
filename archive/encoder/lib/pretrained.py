"""Load public ImageNet ConvNeXt weights (timm key layout, safetensors) into ConvNeXtEncoder. Owner: encteacher.
cfg.encoder.pretrained = 'hf:<repo_id>' (downloaded with huggingface_hub into HF_HOME) or a local .safetensors path.
The licence of the weights is recorded by the caller (see PROGRESS_encteacher.txt / LICENSES.md)."""
import os
import re
import torch


def _map_key(k):
    k = re.sub(r'^stages\.(\d+)\.downsample\.', r'downs.\1.', k)
    k = re.sub(r'^stages\.(\d+)\.blocks\.(\d+)\.mlp\.', r'stages.\1.\2.', k)
    k = re.sub(r'^stages\.(\d+)\.blocks\.(\d+)\.', r'stages.\1.\2.', k)
    return k


def load_pretrained_encoder(encoder, spec):
    from safetensors.torch import load_file
    if spec.startswith('hf:'):
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(spec[3:], 'model.safetensors')
    else:
        path = spec
    sd = load_file(path)
    own = encoder.state_dict()
    new, used = {}, 0
    for k, v in sd.items():
        mk = _map_key(k)
        if mk in own and own[mk].shape == v.shape:
            new[mk] = v
            used += 1
    missing = [k for k in own if k not in new]
    encoder.load_state_dict(new, strict=False)
    print(f'[pretrained] {os.path.basename(path)}: loaded {used}/{len(own)} tensors; missing {len(missing)} {missing[:4]}', flush=True)
    return used, missing
