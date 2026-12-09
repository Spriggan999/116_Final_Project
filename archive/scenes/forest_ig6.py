"""v8 (forest_ig6.py, made by real3/tools/make_v8.py from forest_ig5.py; v7 unchanged): trunks and understorey within
1-3 m of the path: smaller forests (S 40-50 m, fly margin 7 m: same triangle budget -> denser trees), tree spacing floor 2.4-4.0 m (v7 3.2-5.5),
bushes A/14 and plants A/35 (v7 A/18, A/45), fly zone capped 1.6-2.6 m above the highest ground (v7 1.8-3.2).
v7 (forest_ig5.py, made by real3/tools/make_v7.py from forest_ig4.py; v6 unchanged). Gaps measured against the real
M3ED forest flights (realstats.py) and what v7 changes:
  - structure too far away (parallax per metre 0.03 vs real 0.13 rad/m; v6 drones fly up to 16 m over the terrain and look
    over the canopy at the backdrop): fly zone capped at FLY_TOP m above the highest ground, flatter terrain (relief
    0.5-1.6 m) so the cap is low everywhere, smaller forests (S 44-60 m: same triangle budget -> denser trees).
  - understorey: bushes A/18 (v6 A/70), plants A/45 (A/110), grass clumps x2.6 and taller, more dead wood -> the real
    flights' dense low vegetation.
Forests v6 = forest_ig3.py + round-2 SAM 3D stumps (forest_ig3.py is unchanged).
forest_ig4.py: the asset library comes from scenegen6.asset_lib6 (adds /var/tmp/realism-94445/assets_4d/glb6), and two
SAM 3D Objects cut stumps (stump_moss_sam3d, stump_cut_sam3d; CC0 Wikimedia photos, SAM 2.1 masks) are scattered
0.45-0.9 m tall next to the Poly Haven root-flare stumps (which read as low mounds). Output names forest6-*.
Everything below is forest_ig3.py.

    python forest_ig4.py OUT_DIR --count N --seed S [--sky sunny|overcast|random] [--budget 11e6] [--force] [--no-ao]

Changes against forest_ig2.py:
  baked light  Blender Cycles ambient-occlusion bake (ao_bake.py, OptiX, 8 m rays) of the finished scene onto the
               terrain: under the canopy and next to trunks / rocks / logs the sky (ambient) light is reduced. The
               terrain is rebuilt from 8 x 8 patches with unique textures (the scanned forest-floor set re-sampled at
               ~1.2 cm/px + a world-space brightness field) whose occlusion channel carries the AO (ambient term) and
               whose base colour gets AO**0.3 (contact darkening). Two passes, deterministic (AO cached in OUT/.ao).
  structure    a low-frequency density field makes thickets and clearings (same tree count / budget), species grow in
               patches (one noise field per species), undergrowth (bushes, ferns, learned-3D plants) is denser in the
               clearings and lighter under dense canopy; more dead wood near thickets.
  size         70-95 m (v3 50-80), budget 11 M triangles, fly zone >= 10 m inside the backdrop as in v3.
  assets       Infinigen library (ig/glb2_lt: bushes / ferns with 512 px textures) + CC0 scans (assets_cc0/glb_lt) +
               learned-3D (TRELLIS) assets from /var/tmp/realism-94445/assets_l3d/glb if present (kind 'forest_*').
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scenegen2 as sg
from scenegen3 import Builder3
from scenegen4 import resample_tile, sample_tile, ao_sample, BLENDER_PY, AO_BAKE
from forest_ig2 import ground_sets, pano_material, rounded_square, backdrop, FLY_MARGIN
from forest_ig import load_lib
from glb_merge import merge
from scenegen6 import asset_lib6 as asset_lib4   # v6: + assets_4d/glb6

LIB = '/var/tmp/realism-94445/ig/glb2_lt'
FLY_TOP = (1.6, 2.6)    # v8 (v7 1.8-3.2; 1.2-2.2 left no collision-free route): fly-zone ceiling above the highest ground (m)


def ground_patches(B, rng, t, period, S, hgt, ao, npatch=8, px=0.015, ao_albedo=0.3):
    """Terrain from npatch^2 heightfield patches, each with its own texture (unique UV 0..1)."""
    n = hgt.shape[0]
    field = sg.fractal(rng, size=256, octaves=4, base=2).astype(np.float32)
    off = rng.random(2)
    tile = resample_tile(t, int(round(period / px)))
    step = (n - 1) // npatch
    k = 0
    for i in range(0, n - 1, step):
        for j in range(0, n - 1, step):
            h = hgt[i:i + step + 1, j:j + step + 1]
            x0, y0 = j / (n - 1) * S, i / (n - 1) * S; sx = sy = step / (n - 1) * S
            ny, nx = h.shape
            X, Y = np.meshgrid(np.linspace(x0, x0 + sx, nx), np.linspace(y0, y0 + sy, ny))
            gy, gx = np.gradient(h, sy / (ny - 1), sx / (nx - 1))
            nrm = np.stack([-gx, -gy, np.ones_like(h)], -1); nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
            N = int(np.ceil(sx / px))
            Xp, Yp = np.meshgrid(x0 + (np.arange(N) + 0.5) * sx / N, y0 + (np.arange(N) + 0.5) * sy / N)
            s = sample_tile(tile, Xp, Yp, period, off, (False, False))
            f = cv2.remap(field, (Xp / S * 255).astype(np.float32), (Yp / S * 255).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            img = s['img'] * (0.86 + 0.28 * f)[..., None]
            a = ao_sample(ao, ((0, S), (0, S)), Xp, Yp)
            img *= (a ** ao_albedo)[..., None]
            arm = s['arm'].copy(); arm[..., 0] *= a; arm[..., 2] = 0
            half = lambda q: cv2.resize(q, (N // 2, N // 2), interpolation=cv2.INTER_AREA)
            m = B.mat(f'ground{k}', dict(img=img, nrm=np.clip(half(s['nrm']), 0, 255).astype(np.uint8), arm=np.clip(half(arm), 0, 255).astype(np.uint8)), 1.0)
            uv = np.stack([(X - x0) / sx, (Y - y0) / sy], -1)
            B.add(m, np.stack([X, Y, h], -1), nrm, uv, sg.grid_idx(ny, nx))
            k += 1
    return k


def forest(rng, lib, cc, sky='random', budget=11e6, ao=None):
    B = Builder3(rng)
    S = rng.uniform(40, 50)
    overcast = (rng.random() < 0.35) if sky == 'random' else (sky == 'overcast')
    season = 'autumn' if rng.random() < 0.35 else 'summer'
    gts, gnames = ground_sets(rng, season)
    gtile = 2 * rng.uniform(3.5, 5.0)
    blades = [B.material('blade_g', sg.tex_leaves(rng, 'green'), 0.9), B.material('blade_y', sg.tex_leaves(rng, 'yellow'), 0.9)]
    n = 81
    hgt = (sg.fractal(rng, size=n, octaves=4, base=2) - 0.5) * rng.uniform(0.5, 1.6)
    n_patch = ground_patches(B, rng, gts[0], gtile, S, hgt, ao)

    def gz(x, y):
        gx_ = np.clip(np.asarray(x, np.float64) / S * (n - 1), 0.0, n - 1 - 1e-6)
        gy_ = np.clip(np.asarray(y, np.float64) / S * (n - 1), 0.0, n - 1 - 1e-6)
        c0 = gx_.astype(np.int64); r0 = gy_.astype(np.int64)
        c1 = np.minimum(c0 + 1, n - 1); r1 = np.minimum(r0 + 1, n - 1)
        wa = gx_ - c0; wb = gy_ - r0
        return hgt[r0, c0] * (1 - wa) * (1 - wb) + hgt[r0, c1] * wa * (1 - wb) + hgt[r1, c0] * (1 - wa) * wb + hgt[r1, c1] * wa * wb

    skyk = 'overcast' if overcast else 'sunny'
    pm, pname, band, bg = pano_material(B, rng, skyk, rng.uniform(0.85, 1.0) if overcast else rng.uniform(0.95, 1.1))
    inset = 1.0
    backdrop(B, pm, S, gz, float(hgt.mean()) + 1.7, band, inset=inset, u0=rng.uniform(0, 1))
    fm = 7.0   # v8: FLY_MARGIN 10 -> 7 m (smaller forests keep a 26-36 m fly zone)
    B.regions = [dict(label='forest', floor=float(hgt.min()) - 1.0, height=float(np.ptp(hgt)) + 1.0 + float(rng.uniform(*FLY_TOP)),
                      polygon=rounded_square(inset + fm, S - inset - fm, 3.0, step=2.0, arc_n=4))]
    if overcast:
        B.env = dict(background=bg, ambient=(0.66, 0.68, 0.72))           # v3 0.75: AO-baked ground read too bright/yellow
    else:
        el, az = np.radians(rng.uniform(25, 65)), rng.uniform(0, 2 * np.pi); D = 4000.0
        B.light((S / 2 + D * np.cos(el) * np.cos(az), S / 2 + D * np.cos(el) * np.sin(az), D * np.sin(el)), (1.0, 0.95, 0.85), rng.uniform(1.8, 2.6) * D * D)
        B.env = dict(background=bg, ambient=(0.36, 0.41, 0.5))

    rc = 7.0
    def inside(x, y, margin=0.3):
        a, b = inset + margin, S - inset - margin
        if not (a <= x <= b and a <= y <= b):
            return False
        cx = min(max(x, inset + rc), S - inset - rc); cy = min(max(y, inset + rc), S - inset - rc)
        return np.hypot(x - cx, y - cy) <= rc - margin
    def edge_dist(x, y):
        return min(x, y, S - x, S - y) - inset

    # density field: thickets (> 0.6) and clearings (< 0.3)
    dens = sg.fractal(rng, size=64, octaves=3, base=2).astype(np.float32)
    dens = (dens - dens.min()) / max(1e-6, np.ptp(dens))
    def dens_at(x, y):
        return float(dens[int(np.clip(y / S * 63, 0, 63)), int(np.clip(x / S * 63, 0, 63))])

    place = []; tris = {}
    def put(a, x, y, s, sink=0.0, yaw=None):
        place.append((a['path'], (float(x), float(y), float(gz(x, y)) - sink * s), float(rng.uniform(0, 2 * np.pi) if yaw is None else yaw), float(s)))
        tris[a['path']] = tris.get(a['path'], 0) + a['tris']

    def cca(name):
        a = cc.get(name)
        return None if a is None else dict(path=a['path'], tris=a['tris'], height=a['size'][2], size=a['size'])
    A = S * S
    def spot(margin, pref=None):
        """Random point inside; pref 'dense' / 'open' biases towards thickets / clearings."""
        for _ in range(12):
            x, y = rng.uniform(0, S, 2)
            if not inside(x, y, margin):
                continue
            d = dens_at(x, y)
            if pref == 'dense' and rng.random() > 0.25 + d:
                continue
            if pref == 'open' and rng.random() > 1.25 - d:
                continue
            return x, y
        return None
    def scatter(names, count, hmin, hmax, margin=2.5, sink=0.0, by='height', pref=None):
        for _ in range(int(count)):
            a = cca(names[rng.integers(len(names))])
            p = spot(margin, pref)
            if a is None or p is None:
                continue
            ref = a['height'] if by == 'height' else max(a['size'][0], a['size'][1])
            put(a, p[0], p[1], rng.uniform(hmin, hmax) / max(0.02, ref), sink)
    scatter(['dead_tree_trunk', 'dead_tree_trunk_02'], A / 150, 2.5, 6.0, 3, sink=0.05, by='length', pref='dense')
    scatter(['tree_stump_01', 'tree_stump_02'], A / 300, 0.9, 1.6, 2, sink=0.05, by='length', pref='dense')
    scatter(['stump_moss_sam3d', 'stump_cut_sam3d'], A / 350, 0.45, 0.9, 2, sink=0.03, by='height', pref='dense')   # v6
    scatter(['root_cluster_01'], A / 1500, 2.5, 4.0, 3, sink=0.1, by='length')
    scatter(['dry_branches_medium_01', 'pine_roots'], A / 90, 0.8, 1.8, 1.5, sink=0.02, by='length', pref='dense')
    scatter(['rock_moss_set_01', 'rock_moss_set_02'], A / 900, 2.5, 5.0, 3, sink=0.1, by='length')
    scatter(['boulder_01'], A / 1500, 0.6, 1.4, 3, sink=0.15)
    scatter(['stone_01', 'rock_07'], A / 60, 0.15, 0.5, 1, sink=0.2, by='length')
    # learned-3D forest assets (TRELLIS): stumps / fallen trees / ferns / bushes, if generated
    l3d = {k: v for k, v in cc.items() if k.endswith('_l3d') and str(v.get('kind', '')).startswith('forest')}
    for name, v in sorted(l3d.items()):
        kind = v['kind']; a = cca(name); hh = float(v.get('height', 1.0))
        cnt = {'forest_plant': A / 45, 'forest_bush': A / 160, 'forest_deadwood': A / 400, 'forest_rock': A / 500}.get(kind, A / 300) / max(1, sum(1 for w in l3d.values() if w['kind'] == kind))
        for _ in range(int(cnt)):
            p = spot(1.0, 'open' if kind in ('forest_plant', 'forest_bush') else 'dense')
            if p is not None:
                put(a, p[0], p[1], rng.uniform(0.7, 1.3) * hh / max(0.02, a['height']), 0.03)

    # boundary band: bushes + logs along the backdrop (hides its base)
    perim = 4 * (S - 2 * inset)
    bushes = lib.get('bush', [])
    for k in range(int(perim / 1.5)):
        t = rng.uniform(0, perim); side, off = divmod(t, S - 2 * inset)
        dd = rng.uniform(0.6, 3.2)
        x, y = [(inset + off, inset + dd), (S - inset - dd, inset + off), (S - inset - off, S - inset - dd), (inset + dd, S - inset - off)][int(side)]
        if not inside(x, y, 0.4):
            continue
        if bushes and rng.random() < 0.75:
            b = bushes[rng.integers(len(bushes))]
            put(b, x, y, rng.uniform(1.2, 2.4) / max(1.0, b['height']), sink=0.05)
        elif rng.random() < 0.5:
            a = cca(str(rng.choice(['dead_tree_trunk', 'dead_tree_trunk_02', 'dry_branches_medium_01'])))
            if a:
                put(a, x, y, rng.uniform(2.0, 4.0) / max(a['size'][0], a['size'][1]), sink=0.05)
    # understorey: denser in clearings
    def scatter_lib(kind, count, smin, smax, margin=2, sink=0.0, height=None, pref='open'):
        if not lib.get(kind):
            return
        for _ in range(int(count)):
            a = lib[kind][rng.integers(len(lib[kind]))]
            p = spot(margin, pref)
            if p is None:
                continue
            s = rng.uniform(smin, smax) * (height / max(0.05, a['height']) if height else 1.0)
            put(a, p[0], p[1], s, sink)
    scatter_lib('bush', A / 14, 0.6, 1.4, 1.2, height=1.4, pref=None)
    scatter_lib('plant', A / 35, 0.5, 0.9, 0.8, sink=0.02, height=0.5, pref=None)

    # trees: remaining budget, thickets / clearings, species in patches
    trees = lib['tree']
    pines = [t for t in trees if 'pine' in Path(t['path']).stem]
    broad = [t for t in trees if t not in pines]
    k = min(len(broad), int(rng.integers(2, 5)))
    species = [broad[i] for i in rng.choice(len(broad), k, replace=False)]
    if pines and rng.random() < 0.6:
        species += [pines[rng.integers(len(pines))] for _ in range(int(rng.integers(1, 3)))]
    wts = rng.dirichlet(np.ones(len(species)) * 2)
    sp_field = [sg.fractal(rng, size=32, octaves=2, base=2).astype(np.float32) for _ in species]
    used = sum(tris.values())
    mean_tree = float(np.dot(wts, [a['tris'] for a in species]))
    n_max = max(20.0, (budget * 0.93 - used - 0.7e6) / max(1.0, mean_tree))
    spacing = max(rng.uniform(2.4, 4.0), float(np.sqrt(0.9 * S * S / n_max)))
    cand = []
    sp0 = spacing * 0.72                                                  # finer candidate grid, thinned by the density field
    for x in np.arange(sp0 / 2, S, sp0):
        for y in np.arange(sp0 / 2, S, sp0):
            px, py = x + rng.uniform(-0.45, 0.45) * sp0, y + rng.uniform(-0.45, 0.45) * sp0
            if inside(px, py, 0.8):
                cand.append((px, py, dens_at(px, py), rng.random()))
    keep_n = min(len(cand), int(n_max * 0.98))
    score = np.array([c[2] * 1.6 + c[3] for c in cand])                   # dense areas first, random within
    order = np.argsort(-score)[:keep_n]
    pts = [cand[i][:2] for i in sorted(order)]
    for px, py in pts:
        u = int(np.clip(py / S * 31, 0, 31)); v = int(np.clip(px / S * 31, 0, 31))
        w = np.array([wts[i] * np.exp(5.0 * (sp_field[i][u, v] - 0.5)) for i in range(len(species))]); w /= w.sum()
        a = species[rng.choice(len(species), p=w)]
        s = rng.uniform(0.85, 1.35)
        if a['foliage_min_z']:
            s = max(s, 3.0 / a['foliage_min_z'])
        put(a, px, py, min(s, 2.0), sink=0.1)

    # grass clumps (two colours), more in clearings
    nt = int(A * 7.0); c = rng.uniform(0.5, S - 0.5, (nt, 2)); kk = 7
    keep = np.array([inside(x, y, 0.2) and rng.random() < 1.2 - dens_at(x, y) for x, y in c]); c = c[keep]; nt = len(c)
    base = np.repeat(np.column_stack([c, gz(c[:, 0], c[:, 1])]), kk, 0) + np.column_stack([rng.normal(0, 0.05, (nt * kk, 2)), np.zeros(nt * kk)])
    dry = np.repeat(rng.random(nt) < (0.5 if season == 'autumn' else 0.2), kk)
    hh = rng.uniform(0.15, 0.65, nt * kk); w = rng.uniform(0.015, 0.035, nt * kk); lean = rng.normal(0, 0.09, (nt * kk, 3)) * np.array([1, 1, 0])
    for msk, m in ((~dry, blades[0]), (dry, blades[1])):
        if msk.any():
            B.blades(m, base[msk], hh[msk], w[msk], lean[msk])

    info = dict(kind='forest_ig6', size=[round(S, 1)] * 2, spacing=round(spacing, 2), trees=len(pts), species=[Path(a['path']).stem for a in species],
                overcast=bool(overcast), season=season, ground=gnames, panorama=pname, placements=len(place), patches=n_patch,
                l3d=sorted(l3d))
    return B, place, tris, info, (S, hgt)


def build(seed, path, lib, cc, sky, budget, ao=None):
    rng = np.random.default_rng(seed)
    B, place, tris, info, geo = forest(rng, lib, cc, sky, budget, ao)
    tmp = path.parent / f'.base-{path.name}'; tmp2 = path.parent / f'.tmp-{path.name}'
    base_tris = B.write(tmp)
    merge(str(tmp), str(tmp2), place); tmp.unlink(); os.replace(tmp2, path)
    total = base_tris + sum(tris.values())
    info.update(tris_base=base_tris, tris_assets=int(sum(tris.values())), tris_total=int(total))
    return info, geo


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--count', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--lib', default=LIB)
    ap.add_argument('--sky', default='random', choices=['random', 'sunny', 'overcast'])
    ap.add_argument('--budget', type=float, default=11e6, help='triangle budget')
    ap.add_argument('--force', action='store_true'); ap.add_argument('--no-ao', action='store_true')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); (out / '.ao').mkdir(exist_ok=True)
    lib = load_lib(a.lib); cc = asset_lib4()
    print('library', {k: len(v) for k, v in lib.items()}, 'cc0+l3d', len(cc), flush=True)
    for k in range(a.count):
        path = out / f'forest8-{a.seed:03d}-{k:03d}.glb'
        if path.exists() and not a.force:
            print('exists', path); continue
        t0 = time.time(); seed = a.seed * 1000 + k + 6661
        aop = out / '.ao' / f'{path.stem}.png'; ao = None; t_bake = 0.0
        if not a.no_ao:
            if not aop.exists():
                s1 = out / f'.s1-{path.name}'
                info, (S, hgt) = build(seed, s1, lib, cc, a.sky, a.budget, None)
                nn = hgt.shape[0]; X, Y = np.meshgrid(np.linspace(0, S, nn), np.linspace(0, S, nn))
                npz = out / '.ao' / f'{path.stem}.npz'; np.savez(npz, P=np.stack([X, Y, hgt], -1))
                r = int(min(4096, S / 0.03))
                tb = time.time()
                subprocess.run([BLENDER_PY, AO_BAKE, str(s1), str(npz), str(aop), '--res', f'{r}x{r}', '--dist', '8.0', '--samples', '64',
                                '--hide', 'ground,blade,backdrop', '--lift', '0.03'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1500)
                t_bake = time.time() - tb
                s1.unlink(missing_ok=True)
            if aop.exists():
                ao = cv2.imread(str(aop), cv2.IMREAD_GRAYSCALE)
            else:
                print('AO bake failed for', path, flush=True)
        info, _ = build(seed, path, lib, cc, a.sky, a.budget, ao)
        info.update(ao=ao is not None, bake_s=round(t_bake, 1), seconds=round(time.time() - t0, 1))
        line = f'{path} {json.dumps(info)} {info["tris_total"] / 1e6:.2f} M tris {path.stat().st_size / 1e6:.1f} MB'
        print(line, flush=True)
        (out / f'{path.stem}.log').write_text(line + '\n')
