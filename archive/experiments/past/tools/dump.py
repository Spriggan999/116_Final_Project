"""dump.py BIN SET... : run host BIN on every flight, keep est xyz (float32) + gt xyz in past/est/<binname>/<set>__<flight>.npz"""
import sys, os, subprocess, tempfile, numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
b = sys.argv[1]; F = Path(f'/tmp/learned-{os.getuid()}/feeds'); out = Path('/var/tmp/realism-94445/past/est') / Path(b).name; out.mkdir(parents=True, exist_ok=True)
W = int(os.environ.get('W', '4'))
def run(feed):
    o = out / f'{feed.parent.name}__{feed.name}.npz'
    if o.exists(): return
    n = int((feed / 'shape.txt').read_text().split()[0])
    with tempfile.TemporaryDirectory(dir='/var/tmp/realism-94445/past') as td:
        ef = Path(td) / 'e.f64'; subprocess.run([b, str(feed), str(ef)], capture_output=True, timeout=3600)
        est = np.fromfile(ef).reshape(n, -1)
    gt = np.fromfile(feed / 'gt.f64').reshape(n, 7)
    np.savez(o, est=est[:, :7].astype(np.float32), gt=gt.astype(np.float32))
fl = [d for s in sys.argv[2:] for d in sorted((F / s).iterdir()) if (d / 'frames.g8').exists()]
with ThreadPoolExecutor(W) as p: list(p.map(run, fl))
