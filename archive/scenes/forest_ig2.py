"""Forests, version 2 of forest_ig.py (forest_ig.py is unchanged).

    python forest_ig2.py OUT_DIR --count N --seed S [--sky sunny|overcast|random] [--budget 11e6]

Changes against forest_ig.py:
  boundary   the faceted green blobs are gone. A closed backdrop wall (rounded square 1 m inside the scene edge) shows
             an unlit CC0 forest panorama (Poly Haven, chosen to match the sky: sunny or overcast), mapped by azimuth
             and elevation seen from the scene centre at 1.7 m, so beyond the last real trees the forest continues; it
             also closes the flight generator's horizontal free-space probes. A dense band of Infinigen bushes, logs and
             real trees along the wall hides the wall base. Background colour = the panorama's sky colour.
  ground     CC0 photo-scanned forest-floor sets (base colour + normal + AO/roughness), a main and a secondary set
             blended by a smooth mask in 3 variants per scene (breaks the tiling), 3.5-5 m tiles.
  rocks      Poly Haven CC0 scans: moss-covered rock sets, boulder, stones (grey / mossy instead of orange).
  dead wood  Poly Haven CC0 scans: fallen trunks, stumps, root clusters, dry branches, pine roots.
  conifers   Infinigen pine trees if tree_pine*.glb exist in the library (ig_build2.py + ig_tree2.py), else none.
  grass      two blade colours (green + dry) in clumps.
Trees / bushes / ferns: the Infinigen library of forest_ig.py (/var/tmp/realism-94445/ig/glb).
Deterministic from the seed.
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scenegen2 as sg
from scenegen3 import Builder3, cc0, ASSETS, asset_lib
from forest_ig import load_lib
LIB = '/var/tmp/realism-94445/ig/glb2'                    # glb_fix.py copies of ig/glb (+ pines); forest_ig.py keeps ig/glb
from glb_merge import merge

PANO = {'sunny': ['forest_slope', 'monks_forest', 'river_walk_2', 'epping_forest_01'],
        'overcast': ['misty_pines', 'niederwihl_forest', 'muddy_autumn_forest', 'hochsal_forest']}
FLY_MARGIN = 10.0          # m between the backdrop wall and the flyable region
GROUND = {'summer': ['forest_leaves_02', 'forrest_ground_01', 'forest_ground_04', 'leaves_forest_ground', 'brown_mud_leaves_01'],
          'autumn': ['forest_leaves_04', 'dry_decay_leaves', 'brown_mud_leaves_01', 'leaves_forest_ground']}


def mirror4(t):
    """2 x 2 mirrored tiling (seamless, period doubled); normal-map x / y flip with the mirror."""
    def m(a, nrm=False):
        h = a[:, ::-1].copy(); v = a[::-1].copy(); hv = a[::-1, ::-1].copy()
        if nrm:
            h[..., 0] = 255 - h[..., 0]; v[..., 1] = 255 - v[..., 1]; hv[..., 0] = 255 - hv[..., 0]; hv[..., 1] = 255 - hv[..., 1]
        return np.concatenate([np.concatenate([a, h], 1), np.concatenate([v, hv], 1)], 0)
    return dict(img=m(t['img']), nrm=m(t['nrm'], True), arm=m(t['arm']))


def ground_sets(rng, season):
    """One 4096 px forest-floor material covering 2 x 2 texture tiles: main set mirrored (no visible repeat at the
    tile period), a secondary set blended in by a smooth tileable mask, low-frequency brightness variation."""
    names = GROUND[season]
    i, j = rng.choice(len(names), 2, replace=False)
    a, b = mirror4(cc0(names[i], 2048, 1.3)), mirror4(cc0(names[j], 2048, 1.3))
    b = dict(img=b['img'][::-1, ::-1].copy(), nrm=b['nrm'][::-1, ::-1].copy(), arm=b['arm'][::-1, ::-1].copy())
    for key in ('nrm',):
        b[key][..., :2] = 255 - b[key][..., :2]
    m = cv2.resize(sg.fractal(rng, size=512, octaves=4, base=2), (4096, 4096), interpolation=cv2.INTER_CUBIC)
    m = np.clip((m - rng.uniform(0.5, 0.65)) * 3.5 + 0.5, 0, 1)[..., None]
    t = {key: (a[key] * (1 - m) + b[key] * m) for key in ('img', 'nrm', 'arm')}
    lf = cv2.resize(sg.fractal(rng, size=256, octaves=3, base=2), (4096, 4096), interpolation=cv2.INTER_CUBIC)
    t['img'] = t['img'] * (0.85 + 0.3 * lf)[..., None]
    t['nrm'] = t['nrm'].astype(np.uint8); t['arm'] = t['arm'].astype(np.uint8)
    return [t], [names[i], names[j]]


def pano_material(B, rng, sky, gain):
    name = PANO[sky][rng.integers(len(PANO[sky]))]
    im = cv2.cvtColor(cv2.imread(str(ASSETS / 'polyhaven' / 'hdris' / f'{name}.jpg')), cv2.COLOR_BGR2RGB)
    H = im.shape[0]
    top = im[int(0.06 * H):int(0.3 * H)].reshape(-1, 3).astype(np.float32)          # elevation ~35-80 deg
    lum = top.mean(1); bg = top[lum >= np.percentile(lum, 85)].mean(0) / 255.0
    # keep rows from elevation +60 deg down to -30 deg (the wall shows ~ -5 .. +40 deg), 4096 x 2048 px
    y0, y1 = int((0.5 - 72 / 180) * H), int((0.5 + 30 / 180) * H)
    crop = cv2.resize(im[y0:y1], (4096, 2048), interpolation=cv2.INTER_AREA).astype(np.float32) * gain
    m = B.mat('backdrop', dict(img=crop), 1.0, unlit=True)
    # background: half the bright sky colour, half the mean colour where the wall ends (softer edge at the wall top)
    edge = im[int((0.5 - 70 / 180) * H):int((0.5 - 62 / 180) * H)].reshape(-1, 3).mean(0) / 255.0
    bg = 0.5 * bg + 0.5 * edge
    return m, name, (72.0, -30.0), tuple(float(v) for v in np.clip(bg * gain, 0, 1))


def rounded_square(a, b, r, step=1.0, arc_n=10):
    """Counter-clockwise points of the square [a, b]^2 with corner radius r (not closed)."""
    pts = []
    def seg(p, q):
        n = max(2, int(np.linalg.norm(np.subtract(q, p)) / step))
        for t in np.linspace(0, 1, n, endpoint=False):
            pts.append((p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t))
    def arc(cx, cy, t0, t1):
        for t in np.linspace(t0, t1, arc_n, endpoint=False):
            pts.append((cx + r * np.cos(t), cy + r * np.sin(t)))
    seg((a + r, a), (b - r, a)); arc(b - r, a + r, -np.pi / 2, 0)
    seg((b, a + r), (b, b - r)); arc(b - r, b - r, 0, np.pi / 2)
    seg((b - r, b), (a + r, b)); arc(a + r, b - r, np.pi / 2, np.pi)
    seg((a, b - r), (a, a + r)); arc(a + r, a + r, np.pi, 1.5 * np.pi)
    return pts


def backdrop(B, m, S, gz, zc, band, inset=1.0, rc=7.0, e_top=66.0, rows=24, u0=0.0):
    """Closed wall along a rounded square inset from the scene edge, UV = (azimuth, elevation) seen from (S/2, S/2, zc)."""
    pts = rounded_square(inset, S - inset, rc)
    pts.append(pts[0])
    P = np.array(pts); c = np.array([S / 2, S / 2])
    d = np.linalg.norm(P - c, axis=1); az = np.unwrap(np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0]))
    u = u0 - (az - az[0]) / (2 * np.pi)                                    # equirect: azimuth increases to the left
    g = gz(P[:, 0], P[:, 1]) - 0.6
    e0 = np.arctan2(g - zc, d); e1 = np.radians(e_top)
    E = e0[:, None] + (e1 - e0[:, None]) * np.linspace(0, 1, rows)[None]  # (N, rows)
    Z = zc + d[:, None] * np.tan(E)
    pos = np.stack([np.repeat(P[:, :1], rows, 1), np.repeat(P[:, 1:], rows, 1), Z], -1)
    nrm = np.zeros_like(pos); nrm[..., :2] = (c - P)[:, None, :] / d[:, None, None]
    hi, lo = np.radians(band[0]), np.radians(band[1])
    V = (hi - E) / (hi - lo)                                              # 0 at the crop's top row
    UV = np.stack([np.repeat(u[:, None], rows, 1), V], -1)
    B.add(m, pos.reshape(-1, 3), nrm.reshape(-1, 3), UV.reshape(-1, 2), sg.grid_idx(len(P), rows))
    return P


def forest(rng, lib, cc, sky='random', budget=11e6):
    B = Builder3(rng)
    S = rng.uniform(50, 80)
    overcast = (rng.random() < 0.35) if sky == 'random' else (sky == 'overcast')
    season = 'autumn' if rng.random() < 0.35 else 'summer'
    gts, gnames = ground_sets(rng, season)
    ground = [B.mat(f'ground{i}', t, 1.0) for i, t in enumerate(gts)]
    gtile = 2 * rng.uniform(3.5, 5.0)                                   # material covers 2 x 2 tiles
    blades = [B.material('blade_g', sg.tex_leaves(rng, 'green'), 0.9), B.material('blade_y', sg.tex_leaves(rng, 'yellow'), 0.9)]

    n = 81
    hgt = (sg.fractal(rng, size=n, octaves=4, base=2) - 0.5) * rng.uniform(0.6, 2.5)
    step = (n - 1) // 8
    for i in range(0, n - 1, step):
        for j in range(0, n - 1, step):
            B.heightfield(ground, j / (n - 1) * S, i / (n - 1) * S, step / (n - 1) * S, step / (n - 1) * S, hgt[i:i + step + 1, j:j + step + 1], gtile)

    def gz(x, y):
        gx_ = np.clip(np.asarray(x, np.float64) / S * (n - 1), 0.0, n - 1 - 1e-6)
        gy_ = np.clip(np.asarray(y, np.float64) / S * (n - 1), 0.0, n - 1 - 1e-6)
        c0 = gx_.astype(np.int64); r0 = gy_.astype(np.int64)
        c1 = np.minimum(c0 + 1, n - 1); r1 = np.minimum(r0 + 1, n - 1)
        wa = gx_ - c0; wb = gy_ - r0
        return hgt[r0, c0] * (1 - wa) * (1 - wb) + hgt[r0, c1] * wa * (1 - wb) + hgt[r1, c0] * (1 - wa) * wb + hgt[r1, c1] * wa * wb

    # sky / sun first (the panorama is chosen to match)
    skyk = 'overcast' if overcast else 'sunny'
    pm, pname, band, bg = pano_material(B, rng, skyk, rng.uniform(0.85, 1.0) if overcast else rng.uniform(0.95, 1.1))
    inset = 1.0
    backdrop(B, pm, S, gz, float(hgt.mean()) + 1.7, band, inset=inset, u0=rng.uniform(0, 1))
    # flyable region: free-space spawns / roadmap nodes only >= FLY_MARGIN m inside the backdrop (the photo wall is
    # an obvious flat picture close up); the generator reads it as an HSSD region annotation (scenegen3.Builder3.write)
    fm = FLY_MARGIN
    B.regions = [dict(label='forest', floor=float(hgt.min()) - 1.0, height=float(np.ptp(hgt)) + 16.0,
                      polygon=rounded_square(inset + fm, S - inset - fm, 3.0, step=2.0, arc_n=4))]
    if overcast:
        B.env = dict(background=bg, ambient=(0.75, 0.77, 0.8))
    else:
        el, az = np.radians(rng.uniform(25, 65)), rng.uniform(0, 2 * np.pi); D = 4000.0
        B.light((S / 2 + D * np.cos(el) * np.cos(az), S / 2 + D * np.cos(el) * np.sin(az), D * np.sin(el)), (1.0, 0.95, 0.85), rng.uniform(1.8, 2.6) * D * D)
        B.env = dict(background=bg, ambient=(0.32, 0.37, 0.46))

    rc = 7.0
    def inside(x, y, margin=0.3):
        """Inside the backdrop's rounded square by `margin`."""
        a, b = inset + margin, S - inset - margin
        if not (a <= x <= b and a <= y <= b):
            return False
        cx = min(max(x, inset + rc), S - inset - rc); cy = min(max(y, inset + rc), S - inset - rc)
        return np.hypot(x - cx, y - cy) <= rc - margin
    def edge_dist(x, y):
        return min(x, y, S - x, S - y) - inset

    place = []; tris = {}
    def put(a, x, y, s, sink=0.0, yaw=None):
        place.append((a['path'], (float(x), float(y), float(gz(x, y)) - sink * s), float(rng.uniform(0, 2 * np.pi) if yaw is None else yaw), float(s)))
        tris[a['path']] = tris.get(a['path'], 0) + a['tris']

    def cca(name):
        a = cc.get(name)
        return None if a is None else dict(path=a['path'], tris=a['tris'], height=a['size'][2], size=a['size'])
    A = S * S
    # ---- dead wood, rocks (CC0 scans)
    def scatter(names, count, hmin, hmax, margin=2.5, sink=0.0, by='height'):
        for _ in range(int(count)):
            a = cca(names[rng.integers(len(names))])
            if a is None:
                continue
            for _ in range(10):
                x, y = rng.uniform(0, S, 2)
                if inside(x, y, margin):
                    break
            else:
                continue
            ref = a['height'] if by == 'height' else max(a['size'][0], a['size'][1])
            put(a, x, y, rng.uniform(hmin, hmax) / max(0.02, ref), sink)
    scatter(['dead_tree_trunk', 'dead_tree_trunk_02'], A / 300, 2.5, 5.5, 3, sink=0.05, by='length')
    scatter(['tree_stump_01', 'tree_stump_02'], A / 350, 0.9, 1.6, 2, sink=0.05, by='length')
    scatter(['root_cluster_01'], A / 1500, 2.5, 4.0, 3, sink=0.1, by='length')
    scatter(['dry_branches_medium_01', 'pine_roots'], A / 200, 0.8, 1.8, 1.5, sink=0.02, by='length')
    scatter(['rock_moss_set_01', 'rock_moss_set_02'], A / 900, 2.5, 5.0, 3, sink=0.1, by='length')
    scatter(['boulder_01'], A / 1500, 0.6, 1.4, 3, sink=0.15)
    scatter(['stone_01', 'rock_07'], A / 60, 0.15, 0.5, 1, sink=0.2, by='length')

    # ---- boundary band: bushes + logs along the backdrop (hides its base)
    perim = 4 * (S - 2 * inset)
    bushes = lib.get('bush', [])
    for k in range(int(perim / 1.6)):
        t = rng.uniform(0, perim); side, off = divmod(t, S - 2 * inset)
        dd = rng.uniform(0.6, 3.0)
        x, y = [(inset + off, inset + dd), (S - inset - dd, inset + off), (S - inset - off, S - inset - dd), (inset + dd, S - inset - off)][int(side)]
        if not inside(x, y, 0.4):
            continue
        if bushes and rng.random() < 0.75:
            b = bushes[rng.integers(len(bushes))]
            put(b, x, y, rng.uniform(1.2, 2.2) / max(1.0, b['height']), sink=0.05)
        elif rng.random() < 0.5:
            a = cca(str(rng.choice(['dead_tree_trunk', 'dead_tree_trunk_02', 'dry_branches_medium_01'])))
            if a:
                put(a, x, y, rng.uniform(2.0, 4.0) / max(a['size'][0], a['size'][1]), sink=0.05)
    # ---- understorey
    def scatter_lib(kind, count, smin, smax, margin=2, sink=0.0, height=None):
        if not lib.get(kind):
            return
        for _ in range(int(count)):
            a = lib[kind][rng.integers(len(lib[kind]))]
            x, y = rng.uniform(0, S, 2)
            if not inside(x, y, margin):
                continue
            s = rng.uniform(smin, smax) * (height / max(0.05, a['height']) if height else 1.0)
            put(a, x, y, s, sink)
    scatter_lib('bush', A / 90, 0.6, 1.2, 2, height=1.4)
    scatter_lib('plant', A / 120, 0.5, 0.9, 1, sink=0.02, height=0.5)

    # ---- trees: remaining budget
    trees = lib['tree']
    pines = [t for t in trees if 'pine' in Path(t['path']).stem]
    broad = [t for t in trees if t not in pines]
    k = min(len(broad), int(rng.integers(2, 4)))
    species = [broad[i] for i in rng.choice(len(broad), k, replace=False)]
    if pines and rng.random() < 0.6:
        species += [pines[rng.integers(len(pines))] for _ in range(int(rng.integers(1, 3)))]
    wts = rng.dirichlet(np.ones(len(species)) * 2)
    used = sum(tris.values())
    spacing = rng.uniform(3.5, 6.0)
    mean_tree = float(np.dot(wts, [a['tris'] for a in species]))
    n_max = max(20.0, (budget * 0.93 - used - 0.6e6) / max(1.0, mean_tree))
    spacing = max(spacing, float(np.sqrt(0.9 * S * S / n_max)))
    pts = []
    for x in np.arange(spacing / 2, S, spacing):
        for y in np.arange(spacing / 2, S, spacing):
            px, py = x + rng.uniform(-0.45, 0.45) * spacing, y + rng.uniform(-0.45, 0.45) * spacing
            if inside(px, py, 0.8) and (edge_dist(px, py) < 6.0 or rng.random() < 0.8):
                pts.append((px, py))
    for px, py in pts:
        a = species[rng.choice(len(species), p=wts)]
        s = rng.uniform(0.9, 1.3)
        if a['foliage_min_z']:
            s = max(s, 3.0 / a['foliage_min_z'])
        put(a, px, py, min(s, 2.0), sink=0.1)

    # ---- grass clumps (two colours)
    nt = int(A * 3); c = rng.uniform(0.5, S - 0.5, (nt, 2)); kk = 6
    keep = np.array([inside(x, y, 0.2) for x, y in c]); c = c[keep]; nt = len(c)
    base = np.repeat(np.column_stack([c, gz(c[:, 0], c[:, 1])]), kk, 0) + np.column_stack([rng.normal(0, 0.05, (nt * kk, 2)), np.zeros(nt * kk)])
    dry = np.repeat(rng.random(nt) < (0.5 if season == 'autumn' else 0.2), kk)
    hh = rng.uniform(0.12, 0.5, nt * kk); w = rng.uniform(0.015, 0.035, nt * kk); lean = rng.normal(0, 0.09, (nt * kk, 3)) * np.array([1, 1, 0])
    for msk, m in ((~dry, blades[0]), (dry, blades[1])):
        if msk.any():
            B.blades(m, base[msk], hh[msk], w[msk], lean[msk])

    info = dict(kind='forest_ig2', size=[round(S, 1)] * 2, spacing=round(spacing, 2), trees=len(pts), species=[Path(a['path']).stem for a in species],
                overcast=bool(overcast), season=season, ground=gnames, panorama=pname, placements=len(place))
    return B, place, tris, info


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--count', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--lib', default=LIB)
    ap.add_argument('--sky', default='random', choices=['random', 'sunny', 'overcast'])
    ap.add_argument('--budget', type=float, default=11e6, help='triangle budget (~14.5 M failed OptiX BVH compaction)')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    lib = load_lib(a.lib); cc = asset_lib()
    print('library', {k: len(v) for k, v in lib.items()}, 'cc0', len(cc), flush=True)
    for k in range(a.count):
        path = out / f'forest3-{a.seed:03d}-{k:03d}.glb'
        if path.exists() and not a.force:
            print('exists', path); continue
        t0 = time.time()
        rng = np.random.default_rng(a.seed * 1000 + k + 5557)
        B, place, tris, info = forest(rng, lib, cc, a.sky, a.budget)
        tmp = out / f'.base-f-{a.seed:03d}-{k:03d}.glb'; tmp2 = out / f'.tmp-f-{a.seed:03d}-{k:03d}.glb'
        base_tris = B.write(tmp)
        merge(str(tmp), str(tmp2), place); tmp.unlink(); os.replace(tmp2, path)
        total = base_tris + sum(tris.values())
        info.update(tris_base=base_tris, tris_assets=int(sum(tris.values())), tris_total=int(total), seconds=round(time.time() - t0, 1))
        print(path, json.dumps(info), f'{total / 1e6:.2f} M tris', f'{path.stat().st_size / 1e6:.1f} MB', flush=True)
