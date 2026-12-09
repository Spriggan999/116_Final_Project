"""Forests with Infinigen assets (trees, bushes, rocks, logs, plants) on scenegen2's terrain / lighting / sky / boundary
ring.

    python forest_ig.py OUT_DIR --count N --seed S [--lib /var/tmp/realism-94445/ig/glb] [--sky sunny|overcast|random]

Library: GLBs in --lib named tree_*.glb, bush_*.glb, rock_*.glb, log_*.glb, plant_*.glb (made by ig_tree.py /
ig_to_glb.py); a sidecar *.json may give foliage_min_z (lowest leaves) for trees. Each asset is stored once in the
scene GLB and placed by node transforms (glb_merge); the renderer realises every placement, so the total triangle
count (printed) is the sum over placements.
Scene layout follows scenegen2.forest: 50-80 m square, trees on a jittered 3-6 m grid (all within 6 m of the edge,
80 % inside), dense low foliage blobs + bushes along the edge (closes >72 % of the generator's horizontal probes),
logs, rocks, bushes, plants, grass tufts; sun = far point light (shadows) or overcast.
"""
import argparse, json, struct, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scenegen2 as sg
from glb_merge import merge

LIB = '/var/tmp/realism-94445/ig/glb'


def glb_info(path):
    b = open(path, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; j = json.loads(b[20:20 + n])
    tris = 0
    def walk(i):
        nonlocal tris
        nd = j['nodes'][i]
        if 'mesh' in nd:
            for p in j['meshes'][nd['mesh']]['primitives']:
                acc = j['accessors'][p['indices']] if 'indices' in p else j['accessors'][p['attributes']['POSITION']]
                tris += acc['count'] // 3
        for c in nd.get('children', []):
            walk(c)
    for r in j['scenes'][j.get('scene', 0)]['nodes']:
        walk(r)
    lo = np.min([a['min'] for a in j['accessors'] if 'min' in a and len(a['min']) == 3], 0)
    hi = np.max([a['max'] for a in j['accessors'] if 'max' in a and len(a['max']) == 3], 0)
    return tris, lo, hi


def load_lib(lib):
    out = {}
    for p in sorted(Path(lib).glob('*.glb')):
        kind = p.name.split('_')[0]
        if kind not in ('tree', 'bush', 'rock', 'log', 'plant'):
            continue
        tris, lo, hi = glb_info(p)
        meta = json.loads(p.with_suffix('.json').read_text()) if p.with_suffix('.json').exists() else {}
        # glTF is Y-up: height = max y; footprint radius from x / z
        out.setdefault(kind, []).append(dict(path=str(p), tris=tris, height=float(hi[1] - lo[1]),
                                             radius=float(max(abs(lo[0]), abs(hi[0]), abs(lo[2]), abs(hi[2]))),
                                             foliage_min_z=meta.get('foliage_min_z'), meta=meta))
    return out


def leaf_tex(rng, lib):
    """Leaf texture for the boundary blobs: a pad render of a library tree/bush (real Infinigen leaves), else scenegen2's."""
    tiles = []
    for kind in ('tree',):
        for a in lib.get(kind, []):
            d = Path(a['path']).parent.parent / 'bake' / Path(a['path']).stem
            tiles += sorted(d.glob('pad*.png'))
    if not tiles:
        return sg.tex_leaves(rng, 'dark')
    import cv2
    # dense leaf mass: several pad renders (RGBA, real leaves with transparent gaps) composited at random shifts /
    # rotations over a dark mean-leaf background (gaps then read as shadowed leaves, not black holes)
    pick = [tiles[i] for i in rng.choice(len(tiles), min(4, len(tiles)), replace=False)]
    layers = []
    for t in pick:
        im = cv2.imread(str(t), cv2.IMREAD_UNCHANGED)
        if im is None or im.ndim < 3 or im.shape[2] < 4:
            continue
        im = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGRA2RGBA), (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        layers.append(im)
    if not layers:
        return sg.tex_leaves(rng, 'dark')
    mean = np.mean([(l[..., :3] * l[..., 3:]).sum((0, 1)) / max(1e-6, l[..., 3].sum()) for l in layers], 0)
    img = np.ones((512, 512, 3), np.float32) * mean * 0.45
    for _ in range(10):
        l = layers[rng.integers(len(layers))]
        l = np.rot90(l, int(rng.integers(4)))
        l = np.roll(l, tuple(int(v) for v in rng.integers(0, 512, 2)), (0, 1))
        sh = rng.uniform(0.6, 1.0)
        img = img * (1 - l[..., 3:]) + l[..., :3] * sh * l[..., 3:]
    img = img * 255.0 * 0.75
    return img, sg.normal_map(img.mean(-1) / 255.0, 6.0)


def ground_tex(rng, lib_dir, dry):
    """Forest-floor materials: an Infinigen-rendered tile (ig_ground.py, 3 m) as 2 variants (rotated / mirrored),
    else scenegen2's procedural grass ground."""
    tiles = [t for t in sorted((Path(lib_dir).parent / 'ground').glob('ground_*.png')) if '.raw' not in t.name]
    if not tiles:
        return None
    import cv2
    img = cv2.cvtColor(cv2.imread(str(tiles[rng.integers(len(tiles))]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float32)
    # Infinigen's leaf-litter colours are very saturated (pink / orange): pull halfway toward a brown of equal luminance
    g = img.mean(-1, keepdims=True)
    img = 0.5 * img + 0.5 * g * np.array([1.12, 0.95, 0.72], np.float32)
    out = []
    for k in range(2):
        v = np.rot90(img, k) if k else img[:, ::-1]
        v = np.ascontiguousarray(v) * rng.uniform(0.9, 1.05)
        out.append((v, sg.normal_map(cv2.GaussianBlur(v.mean(-1) / 255.0, (0, 0), 1.0), 5.0)))
    return out


def forest_ig(rng, lib, sky='random', budget=11e6, lib_dir=LIB):
    B = sg.Builder(rng)
    S = rng.uniform(50, 80)
    dry = rng.random() < 0.3
    gt = ground_tex(rng, lib_dir, dry)
    if gt:
        ground = [B.material(f'ground{i}', t, 0.95) for i, t in enumerate(gt)]; gtile = 3.0
    else:
        ground = B.variants('ground', lambda: sg.tex_grass_ground(rng, dry), 3, roughness=0.95); gtile = None
    edge_leaves = B.variants('leaves', lambda: leaf_tex(rng, lib), 2, roughness=0.85)
    grass_blade = B.material('blade', sg.tex_leaves(rng, 'yellow' if dry else 'green'), 0.9)

    n = 81
    hgt = (sg.fractal(rng, size=n, octaves=4, base=2) - 0.5) * rng.uniform(0.6, 2.5)
    step = (n - 1) // 8
    for i in range(0, n - 1, step):
        for j in range(0, n - 1, step):
            sub = hgt[i:i + step + 1, j:j + step + 1]
            B.heightfield(ground, j / (n - 1) * S, i / (n - 1) * S, step / (n - 1) * S, step / (n - 1) * S, sub, gtile or rng.uniform(2.5, 4.0))

    def gz(x, y):
        gx_ = np.clip(np.asarray(x, np.float64) / S * (n - 1), 0.0, n - 1 - 1e-6)
        gy_ = np.clip(np.asarray(y, np.float64) / S * (n - 1), 0.0, n - 1 - 1e-6)
        c0 = gx_.astype(np.int64); r0 = gy_.astype(np.int64)
        c1 = np.minimum(c0 + 1, n - 1); r1 = np.minimum(r0 + 1, n - 1)
        wa = gx_ - c0; wb = gy_ - r0
        return hgt[r0, c0] * (1 - wa) * (1 - wb) + hgt[r0, c1] * wa * (1 - wb) + hgt[r1, c0] * (1 - wa) * wb + hgt[r1, c1] * wa * wb

    place = []                                             # (asset path, (x, y, z), yaw, scale)
    tris = {}
    def put(a, x, y, s, sink=0.0):
        place.append((a['path'], (float(x), float(y), float(gz(x, y)) - sink * s), float(rng.uniform(0, 2 * np.pi)), float(s)))
        tris[a['path']] = tris.get(a['path'], 0) + a['tris']

    # trees: a per-scene subset of the library (2-4 species) so a forest is not a uniform mix of everything
    trees = lib['tree']
    k = min(len(trees), int(rng.integers(2, 5)))
    species = [trees[i] for i in rng.choice(len(trees), k, replace=False)]
    wts = rng.dirichlet(np.ones(k) * 2)
    spacing = rng.uniform(3.5, 6.0)
    # triangle budget: the renderer realises every placement; props + bushes take ~25 %, trees the rest
    mean_tree = float(np.dot(wts, [a['tris'] for a in species]))
    n_max = 0.75 * budget / max(1.0, mean_tree)
    spacing = max(spacing, float(np.sqrt(0.85 * S * S / n_max)))
    pts = []
    for x in np.arange(spacing / 2, S, spacing):
        for y in np.arange(spacing / 2, S, spacing):
            px, py = x + rng.uniform(-0.45, 0.45) * spacing, y + rng.uniform(-0.45, 0.45) * spacing
            edge = min(px, py, S - px, S - py) < 6.0
            if edge or rng.random() < 0.8:
                pts.append((px, py, edge))
    for px, py, edge in pts:
        a = species[rng.choice(k, p=wts)]
        s = rng.uniform(0.9, 1.3)
        if a['foliage_min_z']:
            s = max(s, 3.0 / a['foliage_min_z'])          # lowest leaves above ~3 m (drone flies 1-10 m)
        put(a, px, py, min(s, 2.0), sink=0.1)
        if edge:                                          # boundary undergrowth (closes the probes)
            B.blob(edge_leaves, (px, py, float(gz(px, py)) + 1.4), (2.6, 2.6, 2.0), seg=10, rough=0.35)
            if lib.get('bush'):
                b = lib['bush'][rng.integers(len(lib['bush']))]
                for _ in range(2):
                    d = rng.normal(0, 1.2, 2)
                    put(b, px + d[0], py + d[1], rng.uniform(1.0, 1.6) * 2.2 / max(1.0, b['height']), sink=0.05)

    A = S * S
    def scatter(kind, count, smin, smax, margin=3, sink=0.0, height=None):
        if not lib.get(kind):
            return
        for _ in range(int(count)):
            a = lib[kind][rng.integers(len(lib[kind]))]
            x, y = rng.uniform(margin, S - margin, 2)
            s = rng.uniform(smin, smax)
            if height:
                s *= height / max(0.05, a['height'])
            put(a, x, y, s, sink)
    scatter('log', A / 250, 0.8, 1.2, 4, sink=0.05)
    scatter('rock', A / 90, 0.4, 1.6, 2, sink=0.15, height=0.7)
    scatter('bush', A / 70, 0.6, 1.2, 2, height=1.4)
    scatter('plant', A / 30, 0.6, 1.3, 1, sink=0.02, height=0.7)
    # grass tufts (scenegen2 blades: cheap)
    nt = int(A * 4); c = rng.uniform(0.5, S - 0.5, (nt, 2)); kk = 5
    base = np.repeat(np.column_stack([c, gz(c[:, 0], c[:, 1])]), kk, 0) + np.column_stack([rng.normal(0, 0.04, (nt * kk, 2)), np.zeros(nt * kk)])
    hh = rng.uniform(0.12, 0.45, nt * kk)
    B.blades(grass_blade, base, hh, rng.uniform(0.015, 0.035, nt * kk), rng.normal(0, 0.08, (nt * kk, 3)) * np.array([1, 1, 0]))

    overcast = (rng.random() < 0.35) if sky == 'random' else (sky == 'overcast')
    if overcast:
        B.env = dict(background=(0.78, 0.8, 0.83), ambient=(0.75, 0.77, 0.8))
    else:
        el, az = np.radians(rng.uniform(25, 65)), rng.uniform(0, 2 * np.pi); D = 4000.0
        sun = (S / 2 + D * np.cos(el) * np.cos(az), S / 2 + D * np.cos(el) * np.sin(az), D * np.sin(el))
        B.light(sun, (1.0, 0.95, 0.85), rng.uniform(1.8, 2.6) * D * D)
        B.env = dict(background=(0.45, 0.62, 0.92), ambient=(0.32, 0.37, 0.46))
    info = dict(kind='forest_ig', size=[round(S, 1)] * 2, spacing=round(spacing, 2), trees=len(pts),
                species=[Path(a['path']).stem for a in species], overcast=bool(overcast), dry=bool(dry), placements=len(place))
    return B, place, tris, info


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--count', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--lib', default=LIB)
    ap.add_argument('--sky', default='random', choices=['random', 'sunny', 'overcast'])
    ap.add_argument('--budget', type=float, default=11e6, help='approximate triangle budget (scenes of ~14.5 M tris failed in OptiX BVH compaction, code 7001)')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    lib = load_lib(a.lib)
    print('library', {k: len(v) for k, v in lib.items()}, flush=True)
    for k in range(a.count):
        rng = np.random.default_rng(a.seed * 1000 + k + 991)
        B, place, tris, info = forest_ig(rng, lib, a.sky, a.budget, a.lib)
        path = out / f'forestig-{a.seed:03d}-{k:03d}.glb'
        tmp = out / f'.base-{a.seed:03d}-{k:03d}.glb'
        base_tris = B.write(tmp)
        merge(str(tmp), str(path), place)
        tmp.unlink()
        total = base_tris + sum(tris.values())
        info.update(tris_base=base_tris, tris_assets=int(sum(tris.values())), tris_total=int(total))
        print(path, json.dumps(info), f'{total / 1e6:.2f} M tris', f'{path.stat().st_size / 1e6:.1f} MB', flush=True)
