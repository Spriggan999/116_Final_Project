"""Contact sheet of green feed frames: rows = feeds, columns = evenly spaced frames.
    python sheet.py OUT.jpg [--cols 6] [--label] FEED_DIR [FEED_DIR ...]
A feed may be given as DIR@k0:k1 to pick the frame range."""
import sys, argparse
from pathlib import Path
import numpy as np, cv2

ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('feeds', nargs='+'); ap.add_argument('--cols', type=int, default=6)
ap.add_argument('--scale', type=float, default=1.0)
a = ap.parse_args()
rows = []
for spec in a.feeds:
    d, rng = (spec.split('@') + [None])[:2]
    d = Path(d); n, h, w = (int(x) for x in (d / 'shape.txt').read_text().split()[:3])
    fr = np.memmap(d / 'frames.g8', dtype=np.uint8, mode='r', shape=(n, h, w))
    k0, k1 = (int(x) for x in rng.split(':')) if rng else (0, n - 1)
    ks = np.linspace(k0 + 20, k1 - 20, a.cols).astype(int)
    ims = []
    for k in ks:
        im = cv2.cvtColor(np.asarray(fr[k]), cv2.COLOR_GRAY2BGR)
        if (h, w) != (240, 320): im = cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA)
        ims.append(im)
    row = np.concatenate(ims, 1)
    lab = np.zeros((18, row.shape[1], 3), np.uint8)
    cv2.putText(lab, f'{d.parent.name}/{d.name}', (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    rows.append(np.concatenate([lab, row], 0))
out = np.concatenate(rows, 0)
if a.scale != 1.0: out = cv2.resize(out, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_AREA)
cv2.imwrite(a.out, out, [cv2.IMWRITE_JPEG_QUALITY, 88])
print('wrote', a.out, out.shape)
