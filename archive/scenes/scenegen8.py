"""v8 (scenegen8.py, made by real3/tools/make_v8.py from scenegen7.py; v7 unchanged): structure within 1-3 m of the
flight path like the real indoor flights: small buildings (20-34 x 16-26 x 5.5-8 m: real indoor parallax/m 0.15-0.26 means a median depth of 4-7 m), hall 3.2-5.2 m wide and blocked every
5-9 m by pallet-stack islands from alternating sides (a slalom; the hall no longer gives 50 m views), aisles 2.4-3.0 m,
cross aisles every 10-18 m, fly zone capped 1.6-2.8 m above the floor.
v7 (scenegen7.py, made by real3/tools/make_v7.py from scenegen6.py; v6 unchanged). Gaps measured against real indoor
flights (EuRoC machine hall / Vicon room, M3ED arena; realstats.py) and what v7 changes:
  - structure too far away (derotated parallax per metre 0.05-0.08 vs real 0.15-0.25 rad/m): smaller halls 36-75 x 26-44
    x 8-12 m, narrower open hall, and a fly zone (region annotation) capped at FLY_TOP m above the floor -> the drone flies
    at 0.5-4 m between racks and props like hand-flown real flights instead of at 5-8 m in a 100 m hall.
  - lighting too flat / too bright (v6 renders: mean 150, low dynamic range; real: dark halls with bright lamps, windows):
    ambient x AMB_SCALE, lamp power x LAMP_SCALE, more open doors / windows (high-contrast daylight patches); the v7
    sensor layer (sensor7.py) then sets the exposure (auto-exposure) like a real camera.
Procedural BIG warehouses, version 4 (scenegen3.py is unchanged and only imported).

    python scenegen4.py OUT_DIR --count N --seed S [--budget 10.5e6] [--force] [--no-ao]

Changes against scenegen3.py:
  size      60-120 m long, 32-52 m wide, 12-16 m high (v3: 30-60 x 20-40 x 8-14).
  layout    an open central hall along the long axis (the drone's main free space, 12-18 m wide) and, on both sides,
            pallet-rack rows parallel to it: a single row against each long wall plus back-to-back double rows with
            3-3.6 m aisles; cross-aisles split the rows into segments. Each segment has its own style (full height /
            3-4 levels / low shelving / block-stacked floor storage / empty), fill fraction and goods mix -> partially
            empty racks, racks of different heights, no repeating loads. Bay location labels on the beams, aisle signs.
  floor     baked lighting: a Blender Cycles ambient-occlusion bake (ao_bake.py, OptiX) of the finished scene onto the
            floor; the floor is rebuilt from ~12 m chunks with unique textures (scanned concrete re-sampled per 5-7 m
            slab with random offset / flip / dirt variant, saw-cut joints, world-space stains) carrying the AO in the
            occlusion channel (ambient term) and, softly, in the base colour (contact darkening under racks, pallets,
            along walls). Two-pass and deterministic: pass 1 builds the scene for the bake, pass 2 rebuilds it from the
            same seed with the AO (the AO map is cached in OUT/.ao).
  lighting  lamps hang over the aisles and the hall; up to 30 shadow-casting point lights; v3's three schemes.
  doors     dock doors in the short walls at the ends of the hall (open ones show a CC0 panorama + daylight).
v6 (scenegen6.py, copy of scenegen5.py): asset_lib6 adds /var/tmp/realism-94445/assets_4d/glb6 (round 2: SAM 2.1 masks, official
SAM 3D weights): the pallet jack is the 2-view 4DAnything palletjack_4d2 (replaces palletjack_sam3d), 1-2 scissor lifts
(scissorlift_4d2, 2-view 4DAnything) at hall edges, stainless IBC totes (ibc_tote_sam3d) among the hall-edge props.
Output names warehouse6-*. Everything else as v5.
Assets: CC0 (Poly Haven / ambientCG) as in v3, plus learned-3D assets. v5 (scenegen5.py, copy of scenegen4.py): the
forklift and pallet jack come from SAM 3D Objects (/var/tmp/realism-94445/assets_4d/glb: forklift_sam3d replaces the
TRELLIS forklift_l3d, palletjack_sam3d is new; Gaussian-decoder colours) and are used for 70 % of the vehicles instead
of 50 %. Everything else is identical to v4. Deterministic from the seed.
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scenegen2 as sg
from scenegen3 import Builder3, cc0, dirt_variant, cardboard, panorama_crop, Frame2, pallet, forklift, pallet_jack, ASSETS
from glb_merge import merge

L3D = Path('/var/tmp/realism-94445/assets_l3d/glb')
A4D = Path('/var/tmp/realism-94445/assets_4d/glb')        # SAM 3D Objects assets (v5)
P_LEARNED = 0.7
BLENDER_PY = '/var/tmp/realism-94445/ig/venv/bin/python'
AO_BAKE = str(Path(__file__).resolve().parent / 'ao_bake.py')


def asset_lib4():
    out = {}
    for d in (ASSETS / 'glb_lt', L3D):        # glb_lt = glb_lowtex.py copies (GPU memory, see there)
        for p in sorted(d.glob('*.glb')) if d.exists() else []:
            j = p.with_suffix('.json')
            if j.exists():
                out[p.stem] = dict(path=str(p), **json.loads(j.read_text()))
    for key, stem in (('forklift_l3d', 'forklift_sam3d'), ('pallet_jack_l3d', 'palletjack_sam3d')):   # v5: SAM 3D assets
        p = A4D / f'{stem}.glb'
        if p.exists():
            out[key] = dict(path=str(p), **json.loads(p.with_suffix('.json').read_text()))
    return out


A6 = Path('/var/tmp/realism-94445/assets_4d/glb6')
AMB_SCALE = 0.35       # v7: lower ambient -> darker shadows, higher dynamic range
LAMP_SCALE = 1.0
FLY_TOP = (1.6, 2.8)    # v8 (v7 2.2-3.8): fly-zone ceiling above the floor (m)       # round-2 assets (SAM 2.1 masks + official SAM 3D weights), v6


def asset_lib6():
    """asset_lib4 (v5) + every GLB in assets_4d/glb6 under its own stem (forest stumps, warehouse props / vehicles)."""
    out = asset_lib4()
    for p in sorted(A6.glob('*.glb')) if A6.exists() else []:
        j = p.with_suffix('.json')
        if j.exists():
            out[p.stem] = dict(path=str(p), **json.loads(j.read_text()))
    if 'palletjack_4d2' in out:                     # v6: 2-view 4DAnything pallet jack replaces the single-view one
        out['pallet_jack_l3d'] = out['palletjack_4d2']
    return out


# ============================================================================================ unique floor chunks
def resample_tile(t, n):
    """Tile set (img float, nrm, arm) resized to n x n px (area filter: the target pixel size)."""
    f = lambda a: cv2.resize(np.asarray(a, np.float32), (n, n), interpolation=cv2.INTER_AREA)
    return dict(img=f(t['img']), nrm=f(t['nrm']), arm=f(t['arm']) if t.get('arm') is not None else None)


def sample_tile(tile, X, Y, period, off, flip):
    """Sample a tiled texture at world coordinates X, Y (arrays, metres) with wrap; flip (fx, fy) mirrors the tile
    (normal x / y channels inverted accordingly)."""
    n = tile['img'].shape[0]
    u = (X / period + off[0]) * n; v = (Y / period + off[1]) * n
    if flip[0]:
        u = -u
    if flip[1]:
        v = -v
    u = np.mod(u, n).astype(np.float32); v = np.mod(v, n).astype(np.float32)
    out = {}
    for k in ('img', 'nrm', 'arm'):
        if tile.get(k) is None:
            out[k] = None; continue
        out[k] = cv2.remap(tile[k], u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    if flip[0]:
        out['nrm'][..., 0] = 255 - out['nrm'][..., 0]
    if flip[1]:
        out['nrm'][..., 1] = 255 - out['nrm'][..., 1]
    return out


def ao_sample(ao, ext, X, Y):
    """AO map (rows along y from ext[1], cols along x from ext[0]) sampled at world X, Y; 1 where no map."""
    if ao is None:
        return np.ones_like(X, np.float32)
    (x0, x1), (y0, y1) = ext
    R, C = ao.shape
    u = ((X - x0) / (x1 - x0) * C - 0.5).astype(np.float32); v = ((Y - y0) / (y1 - y0) * R - 0.5).astype(np.float32)
    return cv2.remap(ao.astype(np.float32) / 255.0, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def floor_chunks(B, rng, variants, period, L, W, joint, ao, chunk=12.0, px=0.012, ao_albedo=0.4, name='floor'):
    """Floor of unique-texture chunks. Slabs (joint x joint) get a random variant / offset / flip / brightness; joints
    are drawn dark; a world-space low-frequency stain field breaks repetition; AO (if given) goes into the ARM red
    channel (ambient occlusion) and, as AO**ao_albedo, into the base colour. rng use does not depend on `ao`."""
    xs = np.append(np.arange(0, L - 0.5, joint), L); ys = np.append(np.arange(0, W - 0.5, joint), W)
    nsx, nsy = len(xs) - 1, len(ys) - 1
    slab = dict(var=rng.integers(len(variants), size=(nsy, nsx)), off=rng.random((nsy, nsx, 2)),
                flip=rng.random((nsy, nsx, 2)) < 0.5, gain=rng.uniform(0.93, 1.07, (nsy, nsx)))
    stain = sg.fractal(rng, size=256, octaves=5, base=2)                          # world field over the floor
    stain2 = sg.fractal(rng, size=256, octaves=3, base=2)
    nt = int(round(period / px))
    tiles = [resample_tile(v, nt) for v in variants]
    kx = max(1, int(round(chunk / joint))); ky = kx
    count = 0
    for cy in range(0, nsy, ky):
        for cx in range(0, nsx, kx):
            sx0, sx1 = cx, min(nsx, cx + kx); sy0, sy1 = cy, min(nsy, cy + ky)
            x0, x1, y0, y1 = xs[sx0], xs[sx1], ys[sy0], ys[sy1]
            nx, ny = int(np.ceil((x1 - x0) / px)), int(np.ceil((y1 - y0) / px))
            X, Y = np.meshgrid(x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx, y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny)
            img = np.zeros((ny, nx, 3), np.float32); nrm = np.zeros((ny, nx, 3), np.float32); arm = np.zeros((ny, nx, 3), np.float32)
            for j in range(sy0, sy1):
                for i in range(sx0, sx1):
                    m = (X >= xs[i]) & (X < xs[i + 1] + (1e-6 if i + 1 == nsx else 0)) & (Y >= ys[j]) & (Y < ys[j + 1] + (1e-6 if j + 1 == nsy else 0))
                    if not m.any():
                        continue
                    r_, c_ = np.where(m); ra, rb, ca, cb = r_.min(), r_.max() + 1, c_.min(), c_.max() + 1
                    s = sample_tile(tiles[slab['var'][j, i]], X[ra:rb, ca:cb], Y[ra:rb, ca:cb], period, slab['off'][j, i], slab['flip'][j, i])
                    img[ra:rb, ca:cb] = s['img'] * slab['gain'][j, i]; nrm[ra:rb, ca:cb] = s['nrm']
                    arm[ra:rb, ca:cb] = s['arm'] if s['arm'] is not None else (255, 230, 0)
            # world-space stains (darker, slightly warmer patches) and lighter worn traffic areas
            u = (X / L * 255).astype(np.float32); v = (Y / W * 255).astype(np.float32)
            st = cv2.remap(stain.astype(np.float32), u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            st2 = cv2.remap(stain2.astype(np.float32), u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            dark = np.clip((st - 0.58) * 3.0, 0, 0.35)[..., None]
            img = img * (1 - dark) + img * np.array([0.62, 0.58, 0.55], np.float32) * dark
            img *= (0.92 + 0.16 * st2)[..., None]
            # saw-cut joints: 1.5 px dark line with a soft edge
            for xj in xs[sx0 + 1:sx1]:
                c = (xj - x0) / px; d = np.abs(np.arange(nx) + 0.5 - c)
                k = np.clip(1.6 - d, 0, 1) * 0.55; img *= (1 - k)[None, :, None]
            for yj in ys[sy0 + 1:sy1]:
                c = (yj - y0) / px; d = np.abs(np.arange(ny) + 0.5 - c)
                k = np.clip(1.6 - d, 0, 1) * 0.55; img *= (1 - k)[:, None, None]
            a = ao_sample(ao, ((0, L), (0, W)), X, Y)
            img *= (a ** ao_albedo)[..., None]
            arm[..., 0] = arm[..., 0] * a
            arm[..., 2] = 0
            half = lambda q: cv2.resize(q, (max(8, nx // 2), max(8, ny // 2)), interpolation=cv2.INTER_AREA)
            mt = B.mat(f'{name}c{count}', dict(img=img, nrm=np.clip(half(nrm), 0, 255).astype(np.uint8),
                                                 arm=np.clip(half(arm), 0, 255).astype(np.uint8)), 1.0)
            p = np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]], float)
            uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
            B.add(mt, p, np.repeat([[0, 0, 1.0]], 4, 0), uv, [0, 1, 2, 0, 2, 3])
            count += 1
    return count


def label_tex(rng):
    """Rack-beam location labels: white stickers with codes and a barcode, on a 1024 x 256 atlas row."""
    img = np.full((128, 1024, 3), (230, 230, 225), np.float32)
    for k in range(8):
        x0 = k * 128
        cv2.putText(img, f'{chr(65 + int(rng.integers(0, 20)))}{int(rng.integers(1, 40)):02d}-{int(rng.integers(1, 9))}', (x0 + 8, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
        for i in range(40):
            if rng.random() < 0.6:
                xx = x0 + 10 + i * 2.6
                cv2.line(img, (int(xx), 70), (int(xx), 118), (15, 15, 15), 1)
        cv2.rectangle(img, (x0 + 1, 1), (x0 + 126, 126), (160, 160, 160), 2)
    return dict(img=img)


def aisle_sign_tex(rng, n):
    img = np.full((256, 256 * n, 3), (30, 70, 150), np.float32)
    for k in range(n):
        cv2.rectangle(img, (k * 256 + 6, 6), (k * 256 + 249, 249), (240, 240, 240), 6)
        cv2.putText(img, f'{k + 1:02d}', (k * 256 + 40, 175), cv2.FONT_HERSHEY_DUPLEX, 4.0, (245, 245, 245), 9)
    return dict(img=img)


# ============================================================================================ warehouse v4
def warehouse(rng, ao=None, budget=10.5e6):
    lib = asset_lib6()
    B = Builder3(rng)
    L, W, H = rng.uniform(20, 34), rng.uniform(16, 26), rng.uniform(5.5, 8)
    hw = rng.uniform(1.6, 2.6)                                            # half width of the open hall
    # ---- materials (as v3)
    fl = [('concrete_floor_worn_001', 1.25, 0.85, None), ('hangar_concrete_floor', 1.9, 0.6, None), ('concrete_floor_worn_001', 1.0, 1.0, (150, 160, 155)),
          ('concrete_floor_worn_001', 1.0, 1.0, (165, 160, 150))][int(rng.choice(4, p=[0.4, 0.35, 0.12, 0.13]))]
    fbase = cc0(fl[0], 2048, fl[1], fl[2], tint=fl[3])
    fvars = [dirt_variant(rng, fbase, 1.0 + i * 0.6) for i in range(3)]
    block = B.mat('block', cc0('concrete_block_wall', 1024, rng.uniform(1.6, 2.1), 0.6), 1.0)
    cname = str(rng.choice(['corrugated_iron_02', 'worn_corrugated_iron', 'factory_wall', 'box_profile_metal_sheet', 'corrugated_iron_02']))
    ctint = None
    if cname == 'corrugated_iron_02' and rng.random() < 0.5:
        ctint = tuple(rng.choice([(205, 205, 200), (180, 190, 200), (200, 190, 160)]).tolist())
    ct = cc0(cname, 512, 1.35 if ctint is None else 1.0, tint=ctint)
    ct['img'] = cv2.GaussianBlur(ct['img'], (0, 0), 0.8); ct['nrm'] = cv2.GaussianBlur(ct['nrm'], (0, 0), 1.0)
    clad = B.mat('clad', ct, 1.0, 0.3)
    roofdeck = B.mat('roofdeck', cc0(str(rng.choice(['corrugated_iron_02', 'box_profile_metal_sheet'])), 1024, 1.6, 0.4), 1.0, 0.3)
    paint = lambda c: cc0('rusty_metal_sheet', 1024, 1.0, tint=c)
    colc = tuple(rng.choice([(70, 72, 80), (185, 105, 40), (60, 90, 140), (200, 170, 40), (120, 125, 130)]).tolist())
    steel = B.mat('steel', paint(colc), 0.7, 0.2)
    truss = B.mat('truss', paint(tuple(rng.choice([(200, 200, 195), (90, 95, 100), (150, 155, 160)]).tolist())), 0.7, 0.2)
    galv = B.mat('galv', cc0('rusty_metal_sheet', 1024, 1.0, tint=(175, 178, 180)), 0.5, 0.6)
    safety = B.material('safety', sg.tex_safety(rng), 0.6)
    yellow = B.material('yellow', sg.tex_plain(rng, (215, 185, 35), 0.08), 0.6)
    whitep = B.material('whitepaint', sg.tex_plain(rng, (215, 215, 210), 0.06), 0.6)
    greenp = B.material('greenpaint', sg.tex_plain(rng, (70, 120, 75), 0.10), 0.7)
    rack_up = B.mat('rackup', cc0('blue_metal_plate', 1024, 1.5) if rng.random() < 0.6 else paint((40, 70, 150)), 0.6, 0.3)
    rack_bm = B.mat('rackbm', paint(tuple(rng.choice([(215, 110, 30), (220, 160, 30), (200, 60, 40)]).tolist())), 0.6, 0.2)
    shelf_c = B.mat('shelfc', paint(tuple(rng.choice([(110, 115, 120), (40, 90, 60), (60, 70, 120)]).tolist())), 0.6, 0.3)
    wood = [B.mat(f'pallet{i}', cc0(n, 1024, g), 1.0) for i, (n, g) in enumerate([('weathered_planks', 1.8), ('wood_planks', 1.3), ('raw_plank_wall', 1.0)])]
    cb = [cc0('Cardboard002', 1024, 0.95, src='acg'), cc0('Cardboard004', 1024, 0.9, src='acg'), cc0('Cardboard001', 1024, 0.85, src='acg')]
    boxes = [B.mat(f'box{i}', cardboard(rng, cb[i % 3]), 1.0) for i in range(6)]
    wraps = [B.material(f'wrap{i}', sg.tex_wrap(rng), 0.3) for i in range(2)]
    signs = B.material('signs', sg.tex_signs(rng), 0.7)
    labels = B.mat('labels', label_tex(rng), 0.8)
    sprink = B.mat('sprinkler', paint((190, 40, 30)), 0.6, 0.2)
    door = B.mat('door', cc0('painted_metal_shutter', 1024, 1.3), 1.0, 0.3)
    outside = B.mat('outside', dict(img=panorama_crop(rng)), 1.0, unlit=True)
    winimg = panorama_crop(rng, band=(0.0, 0.45), width=0.2)
    window = B.mat('window', dict(img=np.clip(winimg * 1.35, 0, 255)), 1.0, unlit=True)
    sky_light = B.material('skylight', sg.tex_plain(rng, (230, 235, 240), 0.03), 1.0, emissive=((0.95, 0.97, 1.0), 1.4))
    lamp_glow = B.material('lampglow', sg.tex_plain(rng, (255, 250, 235), 0.0), 1.0, emissive=((1.0, 0.96, 0.88), 3.0))
    M = dict(fork_body=B.mat('forkbody', paint(tuple(rng.choice([(220, 170, 30), (210, 90, 30), (60, 120, 60), (200, 40, 35)]).tolist())), 0.5, 0.1),
             dark=B.mat('darkpaint', paint((45, 45, 48)), 0.6, 0.2), steel_dark=B.mat('steeldark', paint((70, 70, 72)), 0.5, 0.5),
             tyre=B.material('tyre', sg.tex_plain(rng, (30, 30, 30), 0.1), 0.9), jack=B.mat('jack', paint((200, 40, 35)), 0.5, 0.2))

    place = []; atris = [0]
    def put(name, x, y, z, yaw, target=None, axis=2, s=1.0):
        a = lib.get(name)
        if a is None:
            return 0.0
        if target:
            s = target / max(1e-6, a['size'][axis])
        place.append((a['path'], (float(x), float(y), float(z)), float(yaw), float(s)))
        atris[0] += a['tris']
        return s
    asset_cap = 0.45 * budget                                             # asset triangles allowed

    # ---- floor: unique chunks with baked AO (pass 2) + markings
    joint = rng.uniform(5, 7)
    period = rng.uniform(2.5, 4.0)
    n_chunks = floor_chunks(B, rng, fvars, period, L, W, joint, ao)
    yh0, yh1 = W / 2 - hw, W / 2 + hw                                     # hall
    lanec = yellow if rng.random() < 0.7 else whitep
    for y in (yh0 + 0.3, yh1 - 0.4):
        B.quad(lanec, (2.0, y, 0.004), (L - 4, 0, 0), (0, 0.10, 0), 1.0)
    if rng.random() < 0.6:                                                # pedestrian walkway along the hall
        y0w = yh0 + 0.6 if rng.random() < 0.5 else yh1 - 2.1
        B.quad(greenp, (2.0, y0w, 0.003), (L - 4, 0, 0), (0, 1.5, 0), 1.0)
        for yy in (y0w, y0w + 1.42):
            B.quad(whitep, (2.0, yy, 0.004), (L - 4, 0, 0), (0, 0.08, 0), 1.0)
    for _ in range(int(rng.integers(4, 10))):                             # floor-marked staging bays along the hall edges
        bw, bd = rng.uniform(2, 4), rng.uniform(1.5, 2.5); x = rng.uniform(3, L - bw - 3)
        y = rng.choice([yh0 + 0.6, yh1 - 0.6 - bd])
        for (a_, b_, c_) in (((x, y), (bw, 0), (0, 0.07)), ((x, y + bd), (bw, 0), (0, 0.07)), ((x, y), (0.07, 0), (0, bd)), ((x + bw, y), (0.07, 0), (0, bd))):
            B.quad(lanec, (a_[0], a_[1], 0.004), (b_[0], b_[1], 0), (c_[0], c_[1], 0), 1.0)
    for _ in range(int(rng.integers(1, 4))):
        x = rng.uniform(3, L - 6); y = rng.choice([yh0 + 0.5, yh1 - 3.0])
        B.quad(safety, (x, y, 0.004), (rng.uniform(1.5, 3), 0, 0), (0, rng.uniform(1.5, 2.5), 0), 1.0)

    # ---- walls, columns, roof (v3 structure, bigger)
    hb = rng.uniform(1.8, 3.0)
    walls = (((0, 0, 0), (L, 0, 0)), ((L, 0, 0), (0, W, 0)), ((L, W, 0), (-L, 0, 0)), ((0, W, 0), (0, -W, 0)))
    for c, e in walls:
        c, e = np.array(c, float), np.array(e, float); n_ = max(1, int(round(np.linalg.norm(e) / 4.0)))
        for i in range(n_):
            B.quad(block, c + e * i / n_, e / n_, (0, 0, hb), 2.0)
            B.quad(clad, c + e * i / n_ + (0, 0, hb), e / n_, (0, 0, H - hb), 3.0)
        nrm = np.cross((0, 0, 1.0), e / np.linalg.norm(e))
        for z in np.arange(hb + 1.8, H - 0.5, rng.uniform(1.8, 2.4)):
            B.beam(steel, c + nrm * 0.08 + (0, 0, z), c + e + nrm * 0.08 + (0, 0, z), 0.12, 0.2)
    bay = rng.uniform(7, 10)
    xcols = np.arange(bay, L - 1, bay)
    for x in xcols:
        for y in (0.25, W - 0.25):
            B.ibeam(steel, (x, y, 0), H, 0.45, 0.03, 'x')
    ycols = [yh0 - 0.45, yh1 + 0.45]                                       # columns line the hall
    for x in xcols:
        for y in ycols:
            B.ibeam(steel, (x, y, 0), H, rng.uniform(0.4, 0.55), 0.03, 'y')
            B.box(safety, (x - 0.32, y - 0.32, 0), (x + 0.32, y + 0.32, 1.2))
        zb, zt = H - 2.0, H - 0.15
        B.beam(truss, (x, 0, zb), (x, W, zb), 0.14, 0.14); B.beam(truss, (x, 0, zt), (x, W, zt), 0.16, 0.16)
        n = int(W / 1.8)
        for k in range(n):
            y0, y1 = k * W / n, (k + 1) * W / n
            B.beam(truss, (x, y0, zb), (x, y1, zt), 0.07, 0.07) if k % 2 == 0 else B.beam(truss, (x, y0, zt), (x, y1, zb), 0.07, 0.07)
            if k > 0:
                B.beam(truss, (x, y0, zb), (x, y0, zt), 0.05, 0.05)
    for y in np.arange(1.5, W, rng.uniform(1.6, 2.3)):
        B.beam(galv, (0, y, H - 0.08), (L, y, H - 0.08), 0.06, 0.15)
    B.patches([roofdeck], (0, 0, H), (0, W, 0), (L, 0, 0), 8.0, 2.4)
    for y in np.arange(3, W, rng.uniform(3.5, 5)):
        B.tube(sprink, [(0.5, y, H - 0.9), (L - 0.5, y, H - 0.9)], 0.04, seg=6)
    zc = rng.uniform(2.8, 3.5)
    for yw in (0.06, W - 0.06):
        B.tube(galv, [(0.5, yw, zc), (L - 0.5, yw, zc)], 0.025, seg=6)
    ytray = rng.choice([yh0 - 1.0, yh1 + 1.0]); ztray = H - rng.uniform(3.0, 3.8)
    B.abox(galv, (0.5, ytray - 0.15, ztray), (L - 0.5, ytray + 0.15, ztray + 0.012))
    for s_ in (-0.15, 0.15):
        B.abox(galv, (0.5, ytray + s_ - 0.006, ztray), (L - 0.5, ytray + s_ + 0.006, ztray + 0.08))
    if rng.random() < 0.8:                                                # duct along the other hall edge
        yd = yh1 + 1.2 if ytray < W / 2 else yh0 - 1.2; zd = H - rng.uniform(2.6, 3.4); rd = rng.uniform(0.3, 0.45)
        B.tube(galv, [(0.5, yd, zd), (L - 0.5, yd, zd)], rd, seg=16, tile=1.0)
        for x in np.arange(2.0, L - 1, 3.0):
            B.tube(galv, [(x, yd, zd - rd - 0.03), (x, yd, zd)], rd + 0.03, seg=16)
            B.tube(M['steel_dark'], [(x, yd, zd + rd), (x, yd, H - 0.08)], 0.01, seg=4)
        for x in np.arange(4.0, L - 2, 6.0):
            B.tube(galv, [(x, yd, zd - rd), (x, yd, zd - rd - 0.25)], rd * 0.6, seg=12, caps=True)

    # ---- rack rows: (face_y, direction into the rack); single rows at the walls, double rows towards the hall
    depth, flue = 1.1, 0.15
    rows = []                                                              # (y_front, sgn): rack spans y_front .. y_front + sgn * depth
    aisle_list = []                                                        # aisle centre lines (lamps, signs)
    for side in (0, 1):
        sgn_in = 1 if side == 0 else -1                                    # from the wall towards the hall
        wall_y = 0.6 if side == 0 else W - 0.6
        hall_y = yh0 - 1.2 if side == 0 else yh1 + 1.2                     # staging lane before the hall columns
        rows.append((wall_y + sgn_in * depth, -sgn_in))                   # wall row, faces the first aisle
        y = wall_y + sgn_in * depth
        while True:
            a_w = rng.uniform(2.4, 3.0)
            ny = y + sgn_in * (a_w + 2 * depth + flue)
            if (ny - hall_y) * sgn_in > 0:
                break
            aisle_list.append(y + sgn_in * a_w / 2)
            f1 = y + sgn_in * a_w                                          # front of the next double row
            rows.append((f1, sgn_in)); rows.append((f1 + sgn_in * (2 * depth + flue), -sgn_in))
            y = ny
        aisle_list.append((y + hall_y) / 2)
    xa = rng.uniform(2.5, 5.0); xb = L - rng.uniform(2.5, 5.0)
    cuts = [xa]
    x = xa
    while True:
        x += rng.uniform(10, 18)
        if x > xb - 10:
            break
        cuts += [x, x + rng.uniform(2.5, 3.5)]
    cuts.append(xb)
    segments = [(cuts[i], cuts[i + 1]) for i in range(0, len(cuts) - 1, 2)]
    styles = ['full', 'medium', 'low', 'floor', 'empty']
    kinds = ['boxes', 'wrap', 'barrels', 'crates', 'plastic', 'mixed_boxes', 'sacks']
    max_lv = min(H - 2.8, 11.0)

    def load(x0, y0, z0, lu, lv, kind, hmax=1.4):
        """Pallet + load, footprint x0..x0+lu, y0..y0+lv on z0 (height <= hmax)."""
        top = pallet(B, wood, Frame2(0, 0, 0), x0, y0, z0, lu, lv) if kind != 'none' else z0
        room = hmax - 0.15
        if kind in ('barrels', 'crates', 'plastic') and atris[0] > asset_cap:
            kind = 'boxes'
        if kind in ('boxes', 'mixed_boxes'):
            nu, nv = int(rng.integers(2, 4)), int(rng.integers(2, 3))
            bh = rng.uniform(0.22, 0.45); nz = max(1, min(int(rng.integers(1, 5)), int(room / bh)))
            bu, bv = lu / nu, lv / nv
            for iz in range(nz):
                for iu in range(nu):
                    for iv in range(nv):
                        if iz == nz - 1 and rng.random() < 0.3:
                            continue
                        j = rng.uniform(-0.02, 0.02, 2)
                        h_ = bh * (rng.uniform(0.7, 1.0) if kind == 'mixed_boxes' else 1.0)
                        B.box(boxes, (x0 + iu * bu + 0.01 + j[0], y0 + iv * bv + 0.01 + j[1], top + iz * bh), (x0 + (iu + 1) * bu - 0.01 + j[0], y0 + (iv + 1) * bv - 0.01 + j[1], top + iz * bh + h_ - 0.002), 0.5)
        elif kind == 'wrap':
            B.box(wraps, (x0 + 0.03, y0 + 0.03, top), (x0 + lu - 0.03, y0 + lv - 0.03, top + rng.uniform(0.5, room)), 1.0)
        elif kind == 'sacks':                                            # stacked sacks: low boxes, alternating
            for iz in range(int(min(rng.integers(3, 8), room / 0.16))):
                for iu in range(2):
                    ox = rng.uniform(-0.03, 0.03)
                    B.box(boxes[4:], (x0 + iu * lu / 2 + 0.03 + ox, y0 + 0.04, top + iz * 0.16), (x0 + (iu + 1) * lu / 2 - 0.03 + ox, y0 + lv - 0.04, top + iz * 0.16 + 0.15), 0.5)
        elif kind == 'barrels':
            name = str(rng.choice(['Barrel_01', 'Barrel_02', 'barrel_03']))
            for iu in range(2):
                for iv in range(2 if lv > 0.9 else 1):
                    put(name, x0 + (iu + 0.5) * lu / 2, y0 + (iv + 0.5) * lv / (2 if lv > 0.9 else 1), top, rng.uniform(0, 6.28), target=0.56, axis=0)
        elif kind == 'crates':
            name = str(rng.choice(['wooden_military_crate', 'wooden_crate_02', 'wooden_crate_01']))
            a = lib.get(name)
            if a:
                s = min(lu / a['size'][0], lv / a['size'][1]) * 0.95; z = top
                for _ in range(int(rng.integers(1, 3))):
                    if z - top + a['size'][2] * s > room:
                        break
                    put(name, x0 + lu / 2, y0 + lv / 2, z, 0.0, s=s); z += a['size'][2] * s
        elif kind == 'plastic':
            name = str(rng.choice(['plastic_crate_01', 'plastic_crate_03', 'industrial_pastic_container']))
            a = lib.get(name)
            if a:
                nu, nv = max(1, int(lu / a['size'][0])), max(1, int(lv / a['size'][1]))
                for iz in range(int(min(rng.integers(1, 4), max(1, room // a['size'][2])))):
                    for iu in range(nu):
                        for iv in range(nv):
                            put(name, x0 + (iu + 0.5) * lu / nu, y0 + (iv + 0.5) * lv / nv, top + iz * a['size'][2], 0.0)

    seg_info = []
    for (y_f, sgn) in rows:
        ylo, yhi = min(y_f, y_f + sgn * depth), max(y_f, y_f + sgn * depth)
        for (s0, s1) in segments:
            style = str(rng.choice(styles, p=[0.55, 0.2, 0.1, 0.1, 0.05]))
            fill = rng.uniform(0.35, 1.0) if style != 'empty' else 0.0
            kp = rng.dirichlet(np.array([3.0, 2.0, 0.5, 0.6, 0.6, 2.0, 0.8]) * 0.8)   # dominant goods per segment (boxes / wrap most common)
            seg_info.append(style)
            if style == 'empty':
                continue
            if style == 'floor':                                          # block-stacked pallets on the floor
                for x in np.arange(s0 + 0.1, s1 - 1.2, 1.3):
                    if rng.random() > fill:
                        continue
                    kind = str(rng.choice(['boxes', 'wrap', 'sacks', 'mixed_boxes']))
                    z = 0.0
                    for _ in range(int(rng.integers(1, 4))):
                        load(x, ylo + 0.05, z, 1.2, min(1.0, yhi - ylo - 0.1), kind, hmax=1.3)
                        z += 1.3 if kind != 'sacks' else 1.0
                continue
            if style == 'full':
                levels = np.arange(0, max_lv, rng.uniform(1.5, 2.0))
            elif style == 'medium':
                levels = np.arange(0, 3.0 + rng.uniform(1.5, 3.5), rng.uniform(1.5, 1.9))
            else:
                levels = np.arange(0, 2.2, rng.uniform(0.5, 0.6))
            gap = levels[1] - levels[0] if len(levels) > 1 else 1.6
            top_z = levels[-1] + min(1.4, gap) + (0.0 if style != 'low' else 0.3)
            pitch = 2.7 if style != 'low' else 1.8
            mup = rack_up if style != 'low' else shelf_c
            xs_up = np.arange(s0, s1 + 0.01, pitch)
            for x in xs_up:
                for dy in (0, depth):
                    yy = y_f + sgn * dy
                    B.box(mup, (x - 0.045, yy - 0.04, 0), (x + 0.045, yy + 0.04, top_z))
                zz = np.linspace(0.15, top_z - 0.2, max(3, int(top_z / 1.0)))
                for k in range(len(zz) - 1):
                    a_, b_ = (0, depth) if k % 2 == 0 else (depth, 0)
                    B.beam(mup, (x, y_f + sgn * a_, zz[k]), (x, y_f + sgn * b_, zz[k + 1]), 0.03, 0.03)
                if style != 'low' and rng.random() < 0.6:
                    B.box(yellow, (x - 0.09, y_f - 0.1, 0), (x + 0.09, y_f + 0.1, 0.4))
            x_end = xs_up[-1]
            for z in levels[1:]:
                for dy in (0, depth):
                    yy = y_f + sgn * dy
                    B.beam(rack_bm if style != 'low' else shelf_c, (s0, yy, z), (x_end, yy, z), 0.05, 0.12 if style != 'low' else 0.05)
                if style == 'low':                                        # shelf deck
                    B.abox(shelf_c, (s0, ylo, z + 0.03), (x_end, yhi, z + 0.05))
            for x in xs_up[:-1]:
                for z in levels:
                    if style != 'low':                                    # location labels on the front beam
                        if z > 0:
                            k8 = int(rng.integers(0, 8)); lz = z - 0.05
                            p0 = np.array([x + 0.3, y_f - sgn * 0.031, lz - 0.04])
                            B.add(labels, [p0, p0 + (0.3, 0, 0), p0 + (0.3, 0, 0.08), p0 + (0, 0, 0.08)], np.repeat([[0, -sgn, 0.0]], 4, 0),
                                  [[k8 / 8, 1], [(k8 + 1) / 8, 1], [(k8 + 1) / 8, 0], [k8 / 8, 0]], [0, 1, 2, 0, 2, 3])
                        hmax = (levels[levels > z][0] - z - 0.25) if (levels > z).any() else 1.5
                        for k in range(2):
                            if rng.random() > fill:
                                continue
                            kind = str(rng.choice(kinds, p=kp))
                            load(x + 0.12 + k * 1.25, ylo - 0.05, z + 0.06, 1.2, 1.2, kind if rng.random() < 0.92 else 'none', hmax=max(0.5, hmax))
                    else:                                                 # shelving: cartons / bins / tote boxes
                        if rng.random() > fill:
                            continue
                        zz0 = z + 0.05; hmax = levels[1] - levels[0] - 0.1 if len(levels) > 1 else 0.5
                        nb = int(rng.integers(1, 5))
                        for b in range(nb):
                            w_ = (pitch - 0.1) / nb
                            hh = rng.uniform(0.2, hmax)
                            B.box(boxes, (x + 0.05 + b * w_ + 0.02, ylo + 0.05, zz0), (x + 0.05 + (b + 1) * w_ - 0.02, yhi - rng.uniform(0.05, 0.4), zz0 + hh), 0.5)
    # aisle signs hanging at aisle ends towards the hall short ends
    sign_m = B.mat('aislesigns', aisle_sign_tex(rng, max(1, len(aisle_list))), 0.8)
    na = max(1, len(aisle_list))
    for k, ya in enumerate(aisle_list):
        for xe, nx_ in ((xa - 0.2, -1.0), (xb + 0.2, 1.0)):
            p0 = np.array([xe, ya - 0.35, 3.6])
            B.add(sign_m, [p0, p0 + (0, 0.7, 0), p0 + (0, 0.7, 0.7), p0 + (0, 0, 0.7)], np.repeat([[nx_, 0, 0.0]], 4, 0),
                  [[k / na, 1], [(k + 1) / na, 1], [(k + 1) / na, 0], [k / na, 0]] if nx_ < 0 else [[(k + 1) / na, 1], [k / na, 1], [k / na, 0], [(k + 1) / na, 0]], [0, 1, 2, 0, 2, 3])
            B.tube(M['dark'], [(xe, ya, 4.3), (xe, ya, H - 0.1)], 0.006, seg=4)

    # ---- lighting: lamps over aisles and hall lines
    scheme = str(rng.choice(['lamps', 'daylight', 'mixed'], p=[0.4, 0.3, 0.3]))
    lx = rng.uniform(7, 10)
    lamp_y = list(aisle_list) + [W / 2 - hw / 2, W / 2 + hw / 2]
    lamps = [(x, y) for x in np.arange(lx / 2, L, lx) for y in lamp_y]
    zl = H - rng.uniform(2.2, 3.0)
    E = LAMP_SCALE * rng.uniform(30, 55) * (zl / 8.0) ** 2 * min(len(lamps), 60)
    warm = np.array(rng.choice([(1.0, 0.92, 0.80), (1.0, 0.98, 0.95), (0.95, 0.97, 1.0)]))
    lamp_kind = str(rng.choice(['pendant', 'strip', 'cone']))
    lamps_on = scheme != 'daylight'
    max_lamp_lights = {'lamps': 30, 'mixed': 18, 'daylight': 0}[scheme]
    order = rng.permutation(len(lamps))
    on = set(order[:max_lamp_lights].tolist())
    lamp_frac = {'lamps': 1.0, 'mixed': 0.6, 'daylight': 0.0}[scheme]
    for k, (x, y) in enumerate(lamps):
        if lamp_kind == 'pendant' and 'hanging_industrial_lamp' in lib:
            s = put('hanging_industrial_lamp', x, y, 0, 0, target=0.55, axis=0)
            hz = lib['hanging_industrial_lamp']['size'][2] * s
            place[-1] = (place[-1][0], (x, y, zl - 0.05), place[-1][2], place[-1][3])
            B.tube(M['dark'], [(x, y, zl - 0.05 + hz), (x, y, H - 0.1)], 0.006, seg=4)
        elif lamp_kind == 'strip' and 'mounted_fluorescent_lights' in lib:
            put('mounted_fluorescent_lights', x, y, zl, 0.0, target=1.2, axis=0)
            for d in (-0.45, 0.45):
                B.tube(M['dark'], [(x + d, y, zl + 0.04), (x + d, y, H - 0.1)], 0.004, seg=4)
        else:
            B.cone(galv, (x, y, zl), 0.28, 0.35, seg=12, jag=0.0)
            B.tube(galv, [(x, y, zl + 0.3), (x, y, H - 0.1)], 0.01, seg=4)
        if lamps_on:
            B.quad(lamp_glow, (x - 0.2, y - 0.2, zl - 0.06), (0, 0.4, 0), (0.4, 0, 0), 1.0)
            if k in on:
                B.light((x, y, zl - 0.25), warm, E * lamp_frac / max(1, len(on)))
    sky = []
    if scheme != 'lamps' or rng.random() < 0.3:
        for x in np.arange(bay / 2, L - 2, bay * (1 if scheme == 'daylight' else 2)):
            if rng.random() < 0.85:
                B.quad(sky_light, (x - 1.0, W / 2 - 3, H - 0.02), (2.0, 0, 0), (0, 6, 0), 2.0); sky.append(x)
    if scheme != 'lamps' and sky:
        sun = np.array([1.0, 0.98, 0.95]) if rng.random() < 0.5 else np.array([0.92, 0.96, 1.0])
        P = E * {'daylight': rng.uniform(0.45, 0.7), 'mixed': rng.uniform(0.25, 0.4)}[scheme]   # v3: 0.9-1.3 / 0.4-0.6 (overexposed in big halls)
        n_sky_l = max(1, min(len(sky), 30 - len(B.lights)))
        for x in sky[:n_sky_l]:
            B.light((x, W / 2, H - 0.8), sun, P / n_sky_l)
    # dock doors in the short walls (hall ends)
    doors = []
    p_open = {'lamps': 0.15, 'daylight': 0.7, 'mixed': 0.5}[scheme]
    for xw, nx_ in ((0.0, 1.0), (L, -1.0)):
        y = yh0 + rng.uniform(0.5, 1.5)
        while y < yh1 - 4.0:
            w = rng.uniform(3.5, 4.5); h = rng.uniform(4, 5.5)
            if y + w > yh1 - 0.5:
                break
            frac = rng.uniform(0.6, 1.0) if rng.random() < p_open else 0.0
            doors.append((xw, y, w, h, frac))
            back = -nx_ * 0.6
            if frac > 0:
                B.quad(outside, (xw + back, y + (w if nx_ > 0 else 0), 0), (0, -w if nx_ > 0 else w, 0), (0, 0, h * frac), 1.0)
                for yy in (y, y + w):
                    B.quad(M['dark'], (xw + back, yy, 0), (-back, 0, 0), (0, 0, h), 1.0)
                if len(B.lights) < 32:
                    B.light((xw - nx_ * 4.0, y + w / 2, 3.0), (1.0, 0.98, 0.95), E * rng.uniform(0.04, 0.08))
            B.quad(door, (xw + nx_ * 0.03, y, h * frac), (0, w, 0), (0, 0, h * (1 - frac) + 0.001), 1.6)
            B.abox(safety, (xw, y - 0.15, 0), (xw + nx_ * 0.3, y, 1.2)); B.abox(safety, (xw, y + w, 0), (xw + nx_ * 0.3, y + w + 0.15, 1.2))
            B.abox(M['steel_dark'], (xw + nx_ * 0.03, y - 0.1, h), (xw + nx_ * 0.5, y + w + 0.1, h + 0.5))
            y += w + rng.uniform(1.5, 3.5)
    for x in np.arange(2, L - 3, rng.uniform(5, 9)):                     # high windows on both long walls
        for yw, s_ in ((W - 0.03, -1), (0.03, 1)):
            B.quad(window, (x, yw, H - 2.8), (2.4, 0, 0), (0, 0, 1.1), 1.0)
            B.abox(M['steel_dark'], (x - 0.04, yw + s_ * 0.05, H - 2.84), (x + 2.44, yw - s_ * 0.01, H - 2.8))
            B.abox(M['steel_dark'], (x - 0.04, yw + s_ * 0.05, H - 1.7), (x + 2.44, yw - s_ * 0.01, H - 1.66))
    for _ in range(int(rng.integers(6, 14))):                             # signs on the short walls and above racks
        s = rng.uniform(0.6, 1.2)
        if rng.random() < 0.5:
            y = rng.uniform(1, W - 2); x = 0.04 if rng.random() < 0.5 else L - 0.04
            B.quad(signs, (x, y, rng.uniform(2.0, 3.5)), (0, s, 0), (0, 0, s * 0.6), 2.0)
        else:
            x = rng.uniform(1, L - 2); y = 0.04 if rng.random() < 0.5 else W - 0.04
            B.quad(signs, (x, y, rng.uniform(H - 4.5, H - 3.2)), (s, 0, 0), (0, 0, s * 0.6), 2.0)

    # ---- staging area along the hall edges (pallets, stacks, vehicles, props), centre of the hall stays open
    def edge_spot(margin_lo=0.3, margin_hi=2.0):
        side = rng.integers(0, 4)
        if side < 2:                                                     # hall edges (inside the hall)
            x = rng.uniform(3, L - 3)
            return (x, yh0 + rng.uniform(margin_lo, margin_hi), 1) if side == 0 else (x, yh1 - rng.uniform(margin_lo, margin_hi), 3)
        # short-wall ends of the hall
        y = rng.uniform(yh0 + 0.5, yh1 - 0.5)
        return (rng.uniform(margin_lo + 0.5, margin_hi + 1.0), y, 0) if side == 2 else (L - rng.uniform(margin_lo + 0.5, margin_hi + 1.0), y, 2)
    kinds_f = ['boxes', 'wrap', 'barrels', 'crates', 'plastic', 'mixed_boxes', 'sacks']
    for _ in range(int(rng.integers(8, 22))):
        x, y, _k = edge_spot(0.5, 1.8)
        kind = str(rng.choice(kinds_f))
        load(x, y, 0.0, 1.2, 0.8, kind)
        if rng.random() < 0.35:
            load(x + 1.3, y, 0.0, 1.2, 0.8, 'none' if rng.random() < 0.5 else kind)
    for _ in range(int(rng.integers(2, 5))):
        x, y, _k = edge_spot(0.4, 1.5); z = 0.0
        for _ in range(int(rng.integers(3, 14))):
            z = pallet(B, wood, Frame2(0, 0, 0), x + rng.uniform(-0.03, 0.03), y + rng.uniform(-0.03, 0.03), z)
    vehicle_spots = []
    for _ in range(int(rng.integers(2, 5))):                              # forklifts at aisle ends / hall edges
        if rng.random() < 0.6 and aisle_list:
            ya = aisle_list[int(rng.integers(len(aisle_list)))]; xe = (xa - 1.5) if rng.random() < 0.5 else (xb + 1.5)
            if not (2.0 < xe < L - 2.0):
                xe = xa + 1.5
            x, y, kk = xe, ya, (0 if xe < L / 2 else 2)
        else:
            x, y, kk = edge_spot(1.2, 2.0)
        vehicle_spots.append((x, y))
        if 'forklift_l3d' in lib and rng.random() < P_LEARNED:
            put('forklift_l3d', x, y, 0.0, kk * np.pi / 2 + rng.normal(0, 0.1), target=2.2, axis=2)
        else:
            forklift(B, M, x, y, int(kk), rng, rng.uniform(0.05, 0.3))
    for _ in range(int(rng.integers(1, 4))):
        x, y, k = edge_spot(0.5, 1.5)
        if 'pallet_jack_l3d' in lib and rng.random() < P_LEARNED:
            put('pallet_jack_l3d', x, y, 0.0, rng.uniform(0, 6.28), target=1.2, axis=2)
        else:
            pallet_jack(B, M, x, y, int(rng.integers(0, 4)))
    if 'scissorlift_4d2' in lib:                                          # v6: scissor lifts at the hall edges
        for _ in range(int(rng.integers(1, 3))):
            x, y, k = edge_spot(0.9, 1.6)
            put('scissorlift_4d2', x, y, 0.0, k * np.pi / 2 + rng.normal(0, 0.1), target=2.1, axis=2)
    props = [('hand_truck', 1.4, 0.6), ('tool_cart', 0.97, 0.6), ('industrial_storage_cart', 1.38, 0.5), ('portable_welding_cart', 1.56, 0.3),
             ('portable_generator', 0.58, 0.3), ('metal_trash_can', 0.91, 0.4), ('propane_tank', 0.55, 0.3), ('small_lpg_tank', 0.64, 0.3),
             ('WetFloorSign_01', 0.63, 0.3), ('wooden_ladder', 1.33, 0.3), ('metal_tool_chest', 0.65, 0.3), ('metal_jerrycan', 0.46, 0.3),
             ('worn_metal_rack', 1.9, 0.4), ('steel_frame_shelves_01', 2.14, 0.4), ('Barrel_01', 0.88, 0.5), ('barrel_03', 0.93, 0.4),
             ('cardboard_box_01', 0.34, 0.5), ('wooden_crate_02', 0.46, 0.4)]
    props += [(n, float(lib[n].get('height', 1.0)), 0.6) for n in lib if n.endswith('_l3d') and lib[n].get('kind') == 'warehouse_prop']
    if 'ibc_tote_sam3d' in lib:                                           # v6: stainless IBC totes
        props += [('ibc_tote_sam3d', 1.2, 0.5)]
    for _ in range(int(rng.integers(14, 32))):
        name, h, p_ = props[rng.integers(len(props))]
        if rng.random() > p_ + 0.4:
            continue
        x, y, k = edge_spot(0.3, 1.6)
        put(name, x, y, 0.0, k * np.pi / 2 + rng.normal(0, 0.15), target=h, axis=2)
        if name == 'ibc_tote_sam3d' and rng.random() < 0.6:               # v6: totes stand in rows of 2-3
            for j in range(int(rng.integers(1, 3))):
                dx, dy = ((1.3 * (j + 1), 0.0) if k % 2 == 1 else (0.0, 1.3 * (j + 1)))
                put(name, x + dx, y + dy, 0.0, k * np.pi / 2 + rng.normal(0, 0.05), target=h, axis=2)
        if name in ('Barrel_01', 'barrel_03') and rng.random() < 0.6:
            for _ in range(int(rng.integers(1, 4))):
                put(name, x + rng.uniform(-0.8, 0.8), y + rng.uniform(-0.6, 0.6), 0.0, rng.uniform(0, 6.28), target=h, axis=2)
    # extinguishers / alarms on the hall columns, electric boxes on the short walls
    for x in xcols:
        for (y, sy_) in ((ycols[0], 1), (ycols[1], -1)):
            if rng.random() < 0.35:
                put('korean_fire_extinguisher_01', x + 0.45, y + sy_ * 0.35, 0.0 if rng.random() < 0.5 else 0.8, (1 if sy_ > 0 else 3) * np.pi / 2, target=0.66, axis=2)
                B.quad(M['jack'], (x + 0.25, y + sy_ * 0.3, 1.6), (0.4, 0, 0), (0, 0, 0.4), 1.0)
            if rng.random() < 0.2:
                put('fire_alarm', x - 0.5, y + sy_ * 0.3, 1.4, (1 if sy_ > 0 else 3) * np.pi / 2, target=0.14, axis=2)
    for _ in range(int(rng.integers(2, 5))):
        xw = 0.25 if rng.random() < 0.5 else L - 0.25; y = rng.uniform(1, W - 1)
        yaw = (1 if xw < 1 else 3) * np.pi / 2
        if rng.random() < 0.5:
            put('utility_box_01', xw, y, 0.0, yaw, target=1.12, axis=2)
        else:
            put('power_box_01', xw, y, rng.uniform(1.2, 1.8), yaw, target=0.5, axis=2)
            B.tube(galv, [(xw, y, rng.uniform(1.7, 2.2)), (xw, y, zc)], 0.02, seg=6)
    for _ in range(int(rng.integers(4, 10))):                             # bollards at aisle ends
        if not aisle_list:
            break
        ya = aisle_list[int(rng.integers(len(aisle_list)))]
        for xe in (xa - 0.4, xb + 0.4):
            B.tube(yellow, [(xe, ya + rng.uniform(-1.6, 1.6), 0), (xe, ya + rng.uniform(-1.6, 1.6), 1.1)], 0.08, seg=10, caps=True)

    # ---- v8: hall blockers: pallet-stack islands from alternating sides every 5-9 m (slalom, short views, surfaces 1-3 m away)
    bx = rng.uniform(3.0, 6.0); bside = int(rng.integers(2)); n_block = 0
    while bx < L - 4.0:
        span = rng.uniform(0.45, 0.65) * (yh1 - yh0)
        y_lo = yh0 if bside == 0 else yh1 - span
        bkind = str(rng.choice(kinds_f)); y = y_lo
        while y + 0.8 <= y_lo + span + 0.05:
            nz = int(rng.integers(1, 3)); z = 0.0
            for iz in range(nz):
                load(bx, y, z, 1.2, 0.8, bkind if iz == nz - 1 else 'boxes', hmax=1.25); z += 1.3
            y += 0.85
        if rng.random() < 0.5:                                             # second pallet row behind (thicker island)
            y = y_lo
            while y + 0.8 <= y_lo + span + 0.05:
                load(bx + 1.25, y, 0.0, 1.2, 0.8, str(rng.choice(kinds_f)), hmax=1.25); y += 0.85
        bside = 1 - bside; n_block += 1; bx += rng.uniform(5.0, 9.0)
    amb = AMB_SCALE * {'lamps': rng.uniform(0.11, 0.17), 'daylight': rng.uniform(0.14, 0.2), 'mixed': rng.uniform(0.12, 0.18)}[scheme]
    B.regions = [dict(label='warehouse', floor=0.3, height=float(rng.uniform(*FLY_TOP)) - 0.3, polygon=[(1.5, 1.5), (L - 1.5, 1.5), (L - 1.5, W - 1.5), (1.5, W - 1.5)])]
    tint = np.array([1.0, 1.0, 1.0]) if scheme == 'lamps' else np.array([0.95, 0.98, 1.05])
    B.env = dict(background=(0.85, 0.87, 0.9), ambient=tuple((amb * tint).tolist()))
    info = dict(kind='warehouse8', blockers=n_block, size=[round(L, 1), round(W, 1), round(H, 1)], hall=round(2 * hw, 1), scheme=scheme, lamp_kind=lamp_kind,
                floor=fl[0], clad=cname, rack_rows=len(rows), segments=len(segments), styles={s: seg_info.count(s) for s in styles},
                lamps=len(lamps), lights=len(B.lights), skylights=len(sky), open_doors=sum(1 for d in doors if d[4] > 0),
                props=len(place), floor_chunks=n_chunks)
    return B, place, info, (L, W)


def build(rng_seed, path, ao=None, budget=10.5e6):
    rng = np.random.default_rng(rng_seed)
    B, place, info, dims = warehouse(rng, ao, budget)
    tmp = path.parent / f'.base-{path.name}'; tmp2 = path.parent / f'.tmp-{path.name}'
    base_tris = B.write(tmp)
    merge(str(tmp), str(tmp2), place); tmp.unlink(); os.replace(tmp2, path)
    lib = asset_lib6(); by_path = {v['path']: v['tris'] for v in lib.values()}
    at = int(sum(by_path.get(p[0], 0) for p in place))
    info.update(tris_base=base_tris, tris_assets=at, tris_total=base_tris + at)
    return info, dims


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--count', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--force', action='store_true')
    ap.add_argument('--budget', type=float, default=10.5e6); ap.add_argument('--no-ao', action='store_true')
    ap.add_argument('--ao-res', type=float, default=0.025, help='AO texel size (m)')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); (out / '.ao').mkdir(exist_ok=True)
    for k in range(a.count):
        path = out / f'warehouse8-{a.seed:03d}-{k:03d}.glb'
        if path.exists() and not a.force:
            print('exists', path); continue
        t0 = time.time(); seed = a.seed * 1000 + k + 4441
        aop = out / '.ao' / f'{path.stem}.png'
        ao = None; t_bake = 0.0
        if not a.no_ao:
            if not aop.exists():
                s1 = out / f'.s1-{path.name}'
                info, (L, W) = build(seed, s1, None, a.budget)
                x = np.linspace(0, L, 2); y = np.linspace(0, W, 2); X, Y = np.meshgrid(x, y)
                npz = out / '.ao' / f'{path.stem}.npz'; np.savez(npz, P=np.stack([X, Y, np.zeros_like(X)], -1))
                rx, ry = int(min(8192, L / a.ao_res)), int(min(8192, W / a.ao_res))
                tb = time.time()
                subprocess.run([BLENDER_PY, AO_BAKE, str(s1), str(npz), str(aop), '--res', f'{rx}x{ry}', '--dist', '3.0', '--samples', '48',
                                '--hide', 'floor', '--lift', '0.01'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1200)
                t_bake = time.time() - tb
                s1.unlink(missing_ok=True)
            if aop.exists():
                ao = cv2.imread(str(aop), cv2.IMREAD_GRAYSCALE)
            else:
                print('AO bake failed for', path, flush=True)
        info, _ = build(seed, path, ao, a.budget)
        info.update(ao=ao is not None, bake_s=round(t_bake, 1), seconds=round(time.time() - t0, 1))
        line = f'{path} {json.dumps(info)} {info["tris_total"] / 1e6:.2f} M tris {path.stat().st_size / 1e6:.1f} MB'
        print(line, flush=True)
        (out / f'{path.stem}.log').write_text(line + '\n')
