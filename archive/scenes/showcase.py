"""Asset review scene: flat textured ground, sun, the given GLB assets in a row (x = 6, 16, 26, ...; y = 0).
   python showcase.py OUT.glb ASSET.glb [ASSET.glb ...] [--gap 10] [--overcast]
Prints a --cams string for preview.sh (one camera per asset, 9 m in front, 1.7 m high, looking at 3 m height)."""
import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import scenegen2 as sg
from glb_merge import merge
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('assets', nargs='+')
ap.add_argument('--gap', type=float, default=10.0); ap.add_argument('--dist', type=float, default=9.0)
ap.add_argument('--look', type=float, default=3.0); ap.add_argument('--overcast', action='store_true')
a = ap.parse_args()
rng = np.random.default_rng(0); B = sg.Builder(rng)
L = a.gap * (len(a.assets) + 1)
g = B.variants('ground', lambda: sg.tex_grass_ground(rng, False), 2, roughness=0.95)
B.heightfield(g, -a.gap, -30, L + a.gap, 60, np.zeros((9, 9)), 3.0)
if a.overcast:
    B.env = dict(background=(0.78, 0.8, 0.83), ambient=(0.75, 0.77, 0.8))
else:
    D = 4000.0; el, az = np.radians(40), np.radians(-60)
    B.light((L / 2 + D * np.cos(el) * np.cos(az), D * np.cos(el) * np.sin(az), D * np.sin(el)), (1, 0.95, 0.85), 2.2 * D * D)
    B.env = dict(background=(0.45, 0.62, 0.92), ambient=(0.32, 0.37, 0.46))
tmp = a.out + '.base.glb'; B.write(tmp)
merge(tmp, a.out, [(p, (a.gap * (i + 0.6), 0.0, 0.0), 0.0, 1.0) for i, p in enumerate(a.assets)])
Path(tmp).unlink()
print(';'.join(f'{a.gap * (i + 0.6)},{-a.dist},1.7,{a.gap * (i + 0.6)},0,{a.look}' for i in range(len(a.assets))))
