import importlib.util, sys, math
from pathlib import Path
ROOT = Path('/var/tmp/realism-94445/enc')
sys.path.insert(0, str(ROOT))
import lib
import torch
import torch.nn as nn
import torch.nn.functional as F
from lib.config import load_config
from lib.synth import synth_batch
spec = importlib.util.spec_from_file_location('recovery_eval', str(ROOT / 'eval.py'))
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
torch.set_num_threads(2)
cfg = load_config(None, ['data.kind=synth', 'data.height=32', 'data.width=32', 'data.batch_size=2', 'train.amp=false'])
class TinyEncoder(nn.Module):
    channels = [3, 3, 3, 3]
    def encode(self, x):
        return [F.avg_pool2d(x, s) for s in (4, 8, 16, 32)]
batches = [synth_batch(2, 32, 32, seed=i, with_real=False) for i in range(2)]
E.make_loader = lambda *a, **kw: batches
metrics = E.linear_probe(TinyEncoder(), cfg, steps=5, val_batches=2, device='cpu')
assert metrics and all(math.isfinite(x) for x in metrics.values()), metrics
assert list(__import__('itertools').islice(E._repeat_batches([1, 2]), 5)) == [1, 2, 1, 2, 1]
try:
    next(E._repeat_batches([]))
except ValueError as e:
    assert 'no batches' in str(e)
else:
    raise AssertionError('empty loader should fail clearly')
print('PASS: full linear probe crosses two finite epochs; all metrics finite; empty loader fails clearly')
print(metrics)
