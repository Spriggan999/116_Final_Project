"""Still previews of a scene GLB with the simulator's renderer (veryhigh fidelity: shadows from point lights).
    python preview.py SCENE.glb OUT.png [--size 640x480] [--fov 105] [--z 1.5] [--n 6]
Picks camera positions inside the scene bounds (from the GLB accessors), looks horizontally in random directions.
"""
import argparse, json, math, os, struct, sys
import numpy as np
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument('scene'); ap.add_argument('out')
ap.add_argument('--size', default='640x480'); ap.add_argument('--fov', type=float, default=105.0)
ap.add_argument('--z', type=float, default=1.5); ap.add_argument('--n', type=int, default=6); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--fidelity', default='veryhigh'); ap.add_argument('--cols', type=int, default=3)
ap.add_argument('--cams', default=None, help='explicit cameras "x,y,z,lx,ly,lz;..." (Z-up, look-at point)')
a = ap.parse_args()
W, H = (int(v) for v in a.size.split('x'))

b = open(a.scene, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; j = json.loads(b[20:20 + n])
lo = np.min([acc['min'] for acc in j['accessors'] if 'min' in acc], 0); hi = np.max([acc['max'] for acc in j['accessors'] if 'max' in acc], 0)
# glTF Y-up -> renderer Z-up: (x, -z, y)
xmin, xmax, ymin, ymax = lo[0], hi[0], -hi[2], -lo[2]

import hyperlux
from hyperlux.camera import CameraSpec, RGB
scene = hyperlux.load_scene(a.scene, fidelity=a.fidelity)
r = hyperlux.HyperLux(width=W, height=H, batch_size=a.n, cameras=(CameraSpec("front", (RGB("rgba8"),)),), fidelity=a.fidelity)
r.init(scene)
rng = np.random.default_rng(a.seed); cams = []
if a.cams:
    cl = [np.array([float(v) for v in c.split(',')]) for c in a.cams.split(';')]
    a.n = len(cl)
    r = hyperlux.HyperLux(width=W, height=H, batch_size=a.n, cameras=(CameraSpec("front", (RGB("rgba8"),)),), fidelity=a.fidelity)
    r.init(scene)
    cams = [r.camera(position=c[:3], look_at=c[3:], fov=a.fov) for c in cl]
for k in range(a.n if not a.cams else 0):
    p = np.array([rng.uniform(xmin + 0.25 * (xmax - xmin), xmax - 0.25 * (xmax - xmin)), rng.uniform(ymin + 0.25 * (ymax - ymin), ymax - 0.25 * (ymax - ymin)), a.z])
    yaw = rng.uniform(0, 2 * math.pi); pitch = math.radians(rng.uniform(-10, 15))
    cams.append(r.camera(position=p, look_at=p + np.array([math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), math.sin(pitch)]), fov=a.fov))
r.set_cameras(np.stack(cams)); r.render()
img = np.asarray(r.outputs[RGB("rgba8")].read())[..., :3]
rows = [np.concatenate(list(img[i:i + a.cols]), 1) for i in range(0, a.n, a.cols)]
import cv2
cv2.imwrite(a.out, cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))
print(a.out, img.shape, 'mean', img.mean(axis=(0, 1, 2)).round(1) if img.ndim == 4 else img.mean())
