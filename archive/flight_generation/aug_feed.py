"""Apply camera effects offline to a 320x240 green replay feed (frames.g8) -> new feed folder.
Used to find which part of real_camera.py hurts a model (rolling shutter cannot be added offline).
    python aug_feed.py SRC_FEED_DIR DST_FEED_DIR EFFECT[,EFFECT...] [--seed S]
EFFECT: noise (shot+read noise at high gain), gain (auto-exposure gain swings, smooth, +-40 %), vig (vignetting),
        soft (lens softness), dark (underexposed: x0.35 then noise), all (= noise,gain,vig,soft)
"""
import sys, shutil, argparse
from pathlib import Path
import numpy as np
import cv2

ap = argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('dst'); ap.add_argument('effects'); ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
src, dst = Path(a.src), Path(a.dst)
eff = set(a.effects.split(','))
if 'all' in eff:
    eff |= {'noise', 'gain', 'vig', 'soft'}
nf, h, w = (int(v) for v in (src / 'shape.txt').read_text().split()[:3])
fr = np.fromfile(src / 'frames.g8', np.uint8).reshape(nf, h, w)
rng = np.random.default_rng(a.seed + hash(src.name) % 10000)
tmp = dst.with_name(dst.name + '.tmp')
if tmp.exists():
    shutil.rmtree(tmp)
shutil.copytree(src, tmp, ignore=shutil.ignore_patterns('frames.g8'))
lin = np.power(fr.astype(np.float32) / 255.0, 2.2)
if 'soft' in eff:
    s = rng.uniform(0.15, 0.4)                                                 # ~0.3-0.8 px at 640 -> half at 320
    lin = np.stack([cv2.GaussianBlur(f, (0, 0), s) for f in lin])
if 'vig' in eff:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rr = ((xx - (w - 1) / 2) ** 2 + (yy - (h - 1) / 2) ** 2) / (((w - 1) / 2) ** 2 + ((h - 1) / 2) ** 2)
    lin = lin * (1 - rng.uniform(0.15, 0.45) * rr)[None]
g = np.ones(nf, np.float32)
if 'gain' in eff:                                                              # smooth AE-like gain trajectory
    walk = np.cumsum(rng.normal(0, 0.06, nf)); walk -= np.convolve(walk, np.ones(40) / 40, mode='same')
    g = np.exp(np.clip(walk, -0.5, 0.35)).astype(np.float32)
if 'dark' in eff:
    g = g * 0.35
lin = lin * g[:, None, None]
if 'noise' in eff or 'dark' in eff:
    fw = rng.uniform(2000, 8000) / 4.0                                         # 2x2 binning of 640 -> 320 averages 4 pixels
    gain_noise = rng.uniform(2.0, 8.0)                                         # high gain (short exposures)
    sig = np.sqrt(np.clip(gain_noise * lin / fw, 0, None) + (gain_noise * 4.0 / fw) ** 2)
    lin = lin + sig * rng.standard_normal(lin.shape).astype(np.float32)
out = np.clip(np.rint(np.power(np.clip(lin, 0, 1), 1 / 2.2) * 255), 0, 255).astype(np.uint8)
out.tofile(tmp / 'frames.g8')
if dst.exists():
    shutil.rmtree(dst)
tmp.rename(dst)
