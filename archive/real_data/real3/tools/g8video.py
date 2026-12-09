"""green feed -> mp4 (side by side if several feeds):  python g8video.py OUT.mp4 FEED [FEED ...] [--seconds 30] [--start 0]"""
import sys, argparse
from pathlib import Path
import numpy as np, cv2
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('feeds', nargs='+'); ap.add_argument('--seconds', type=float, default=30); ap.add_argument('--start', type=float, default=0)
a = ap.parse_args()
F = []
for d in map(Path, a.feeds):
    n, h, w = (int(x) for x in (d / 'shape.txt').read_text().split()[:3]); F.append((d.name, np.memmap(d / 'frames.g8', dtype=np.uint8, mode='r', shape=(n, h, w))))
k0 = int(a.start * 20); k1 = min(min(len(f) for _, f in F), k0 + int(a.seconds * 20))
vw = None
for k in range(k0, k1):
    row = []
    for name, f in F:
        im = cv2.cvtColor(np.asarray(f[k]), cv2.COLOR_GRAY2BGR)
        cv2.putText(im, name[:40], (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1, cv2.LINE_AA); row.append(im)
    im = np.concatenate(row, 1)
    if vw is None: vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*'mp4v'), 20, (im.shape[1], im.shape[0]))
    vw.write(im)
vw.release(); print('wrote', a.out, k1 - k0, 'frames')
