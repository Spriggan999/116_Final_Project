"""trim_side.py DIR: rewrite every ENC1 side file under DIR with only channels 0, 1 (ln depth, ln sigma)."""
import sys, numpy as np
from pathlib import Path
for p in Path(sys.argv[1]).rglob('*.bin'):
    hd = np.fromfile(p, np.int32, 5)
    if hd[4] <= 2: continue
    a = np.fromfile(p, np.float16, offset=20).reshape(hd[1], hd[2], hd[3], hd[4])[..., :2].copy()
    hd[4] = 2; t = p.with_suffix('.tmp')
    with open(t, 'wb') as f: hd.tofile(f); a.tofile(f)
    t.replace(p)
print('trimmed to 2 channels')
