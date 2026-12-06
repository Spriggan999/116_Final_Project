"""Explicit reuse of existing neural weights with a different estimator baseline.

Training provenance remains immutable: a compatible inference baseline is not a
claim that the weights were retrained or re-evaluated on that baseline.
"""
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_provenance(root, name, baseline):
    root = Path(root)
    directory = root/'models'/name
    info = json.loads((directory/'training.json').read_text())
    current = digest(baseline)
    if info.get('public_episodes_used') is not False:
        raise RuntimeError(f'Invalid training provenance for {name}: public episode usage')
    if info['base_sha256'] == current:
        return info
    manifest = json.loads((root/'baseline_compatibility.json').read_text())
    entry = manifest['models'][name]
    if (manifest['inference_base_sha256'] != current
            or entry['trained_base_sha256'] != info['base_sha256']
            or manifest['trained_snapshot_sha256'] != digest(root/'base/previous_solution.cpp')
            or entry['trained_base_sha256'] != manifest['trained_snapshot_sha256']
            or entry['weights_sha256'] != digest(directory/'weights.h')
            or entry['training_metadata_sha256'] != digest(directory/'training.json')):
        raise RuntimeError(f'Stale baseline/weight compatibility record for {name}; rerun adapt_baselines.py')
    return dict(info, inference_base_sha256=current, baseline_adaptation=entry)
