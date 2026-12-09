"""validate.py [--delete]: per tag dir, count valid trajectories; all-NaN or first-frame-NaN trajectories are treated as failed runs
(missing feed) and deleted with --delete. Prints incomplete tags."""
import sys, glob, os, numpy as np
from pathlib import Path
EXP = {'rsel2': 119, 'rdev2': 172}
dele = '--delete' in sys.argv; bad = 0; inc = []
for d in sorted(Path('/tmp/fin-94445/traj').iterdir()):
    n = 0
    for f in d.glob('*.npy'):
        if f.stem.endswith('.part'): continue
        a = np.load(f)
        if not np.isfinite(a[0]).all():
            bad += 1
            if dele: f.unlink()
            continue
        n += 1
    e = next((v for k, v in EXP.items() if f'_{k}_' in d.name), 152)
    if n != e: inc.append(f'{d.name} {n}/{e}')
print('nan-start trajectories', bad, '(deleted)' if dele else ''); print('incomplete', len(inc)); print('\n'.join(inc))
