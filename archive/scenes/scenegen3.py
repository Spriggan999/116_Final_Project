"""Procedural warehouses, version 3 (scanned CC0 materials + CC0 props).

Starts from scenegen2.warehouse (same building structure: I-beam columns, trusses, purlins, block + clad walls, racks
along the walls, open centre) and changes:
  materials  Poly Haven / ambientCG CC0 photo-scanned PBR sets (base colour + OpenGL normal + AO/roughness/metal
             packed "arm" map -> glTF metallicRoughness + occlusion): concrete floors (3 dirt/stain variants per scene),
             concrete block, corrugated / profiled cladding, painted steel (scanned paint-on-metal tinted per scene),
             roller-door slats, plank pallets, cardboard (with tape / labels drawn on top).
  props      real pallet geometry (deck boards, blocks, bottom boards); varied rack loads (boxes, shrink wrap, barrels,
             crates, plastic crates, empty pallets); procedural forklifts and pallet jacks; Poly Haven CC0 models
             (barrels, crates, hand trucks, carts, welding cart, generator, gas tanks, tyres, extinguishers, electric
             boxes, shelves, ladders, trash cans, wet-floor signs, hanging lamps / strip lights); round ducts with hangers
             along a wall; cable trays; floor markings (lanes, bay outlines, walkway hatching).
  lighting   three schemes: lamps only (closed building), daylight (skylight strips + light through open doors,
             lamps off), mixed; total light power kept in the same range as v2 (balanced exposure). Open doors and
             windows show an unlit crop of a CC0 outdoor panorama.
Everything is deterministic from the seed. Assets: /var/tmp/realism-94445/assets_cc0 (cc0_fetch.py + ph_convert.py).

    python scenegen3.py OUT_DIR --count N --seed S
"""
import argparse, io, json, sys
from pathlib import Path
import numpy as np
import cv2
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scenegen2 as sg
from glb_merge import merge

ASSETS = Path('/var/tmp/realism-94445/assets_cc0')
PH = ASSETS / 'polyhaven' / 'textures'


# ============================================================================================ CC0 materials
def _rgb(path, size):
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if size and im.shape[0] != size:
        im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def cc0(name, size=1024, gain=1.0, sat=1.0, tint=None, src='ph'):
    """(albedo float RGB, normal uint8, arm uint8) of a downloaded CC0 set. tint: multiply the (normalised) luminance
    detail by this RGB paint colour (keeps the scanned wear, changes the colour)."""
    if src == 'acg':
        d = ASSETS / 'ambientcg' / name
        img = _rgb(next(d.glob('*_Color.jpg')), size).astype(np.float32)
        nrm = _rgb(next(d.glob('*_NormalGL.jpg')), size)
        r = _rgb(next(d.glob('*_Roughness.jpg')), size)[..., 0]
        arm = np.stack([np.full_like(r, 255), r, np.zeros_like(r)], -1)
    else:
        d = PH / name
        img = _rgb(d / 'diff.jpg', size).astype(np.float32)
        nrm = _rgb(d / 'nor_gl.jpg', size)
        arm = _rgb(d / 'arm.jpg', size) if (d / 'arm.jpg').exists() else None
    if tint is not None:
        lum = img.mean(-1, keepdims=True); lum = lum / max(1.0, lum.mean())
        img = np.clip(lum, 0, 2) * np.array(tint, np.float32)
    if sat != 1.0:
        g = img.mean(-1, keepdims=True); img = g + (img - g) * sat
    return dict(img=img * gain, nrm=nrm, arm=arm)


def dirt_variant(rng, t, amount=1.0):
    """Copy of a floor/wall set with extra stains, scuffs and tyre marks (variation between slabs)."""
    img = t['img'].copy(); S = img.shape[0]
    mean = img.reshape(-1, 3).mean(0)
    sg.blotches(rng, img, int(rng.integers(2, 6) * amount), S // 30, S // 6, tuple(0.55 * mean), 0.5, size=S)
    sg.blotches(rng, img, int(rng.integers(1, 4) * amount), S // 20, S // 5, tuple(1.15 * mean), 0.3, size=S)
    for _ in range(int(rng.integers(0, 4) * amount)):
        c = rng.integers(-S // 2, S + S // 2, 2); r = int(rng.integers(S // 3, S * 2)); a0 = rng.uniform(0, 360)
        ov = img.copy()
        cv2.ellipse(ov, (int(c[0]), int(c[1])), (r, r), 0, a0, a0 + rng.uniform(20, 60), tuple(float(v) for v in 0.45 * mean), int(rng.integers(S // 120, S // 60)))
        img = 0.6 * img + 0.4 * ov
    return dict(img=img * rng.uniform(0.95, 1.05), nrm=t['nrm'], arm=t['arm'])


def cardboard(rng, base):
    """Cardboard with tape, printed labels and a barcode sticker drawn on the scanned texture."""
    img = base['img'].copy(); S = img.shape[0]
    img *= rng.uniform(0.85, 1.1)
    w = S // 10
    tape = np.array(rng.choice([(190, 165, 120), (205, 200, 190), (170, 140, 95)]), np.float32)
    img[S // 2 - w // 2:S // 2 + w // 2] = img[S // 2 - w // 2:S // 2 + w // 2] * 0.25 + tape * 0.75
    if rng.random() < 0.7:
        x0, y0 = int(rng.integers(S // 10, S // 2)), int(rng.integers(S // 10, S // 3))
        cv2.rectangle(img, (x0, y0), (x0 + S // 3, y0 + S // 5), (235, 235, 230), -1)
        for k in range(3):
            cv2.line(img, (x0 + 10, y0 + 20 + k * 22), (x0 + S // 3 - 30 - 40 * k, y0 + 20 + k * 22), (40, 40, 40), 5)
        for k in range(28):
            if rng.random() < 0.6:
                xx = x0 + 10 + k * 8
                cv2.line(img, (xx, y0 + S // 5 - 50), (xx, y0 + S // 5 - 12), (25, 25, 25), int(rng.integers(2, 5)))
    if rng.random() < 0.5:
        txt = str(rng.choice(['FRAGILE', 'THIS SIDE UP', 'KEEP DRY', 'LOT 4471', 'HANDLE WITH CARE', 'B-17']))
        cv2.putText(img, txt, (int(S * 0.08), int(S * 0.85)), cv2.FONT_HERSHEY_SIMPLEX, S / 500, (45, 35, 25), max(2, S // 200))
    return dict(img=img, nrm=base['nrm'], arm=base['arm'])


def panorama_crop(rng, which=None, band=(-0.06, 0.30), width=0.35):
    """Unlit 'outside' texture: a horizontal crop of a CC0 outdoor panorama (elevation band in radians/pi)."""
    hd = sorted((ASSETS / 'polyhaven' / 'hdris').glob('*.jpg'))
    p = hd[rng.integers(len(hd))] if which is None else ASSETS / 'polyhaven' / 'hdris' / f'{which}.jpg'
    im = cv2.imread(str(p)); H, W = im.shape[:2]
    x0 = int(rng.uniform(0, 1 - width) * W)
    y0, y1 = int((0.5 - band[1]) * H), int((0.5 - band[0]) * H)
    im = cv2.resize(im[y0:y1, x0:x0 + int(width * W)], (1024, 512), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32)


# ============================================================================================ builder with PBR maps
class Builder3(sg.Builder):
    def mat(self, name, t, roughness=1.0, metallic=0.0, emissive=None, unlit=False, emissive_tex=False):
        self.materials.append(dict(name=name, img=np.clip(t['img'], 0, 255).astype(np.uint8), normal=t.get('nrm'),
                                   arm=t.get('arm'), rough=roughness, metal=metallic, emissive=emissive, unlit=unlit,
                                   emissive_tex=emissive_tex))
        return len(self.materials) - 1

    def material(self, name, tex, roughness=0.8, metallic=0.0, emissive=None):
        img, nrm = tex
        return self.mat(name, dict(img=img, nrm=nrm), roughness, metallic, emissive)

    # axis-aligned box from two corners in any order
    def abox(self, m, a, b, tile=1.0):
        a, b = np.asarray(a, float), np.asarray(b, float)
        self.box(m, np.minimum(a, b), np.maximum(a, b), tile)

    def write(self, path):
        blob = bytearray(); views, accessors, meshes, nodes, images, textures, materials = [], [], [], [], [], [], []

        def view(data, target=None):
            while len(blob) % 4:
                blob.append(0)
            v = dict(buffer=0, byteOffset=len(blob), byteLength=len(data))
            if target:
                v['target'] = target
            blob.extend(data); views.append(v); return len(views) - 1

        def image(arr, png=False):
            if png:
                buf = io.BytesIO(); Image.fromarray(arr).save(buf, format='PNG', compress_level=6); data, mime = buf.getvalue(), 'image/png'
            else:
                ok, enc = cv2.imencode('.jpg', cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90]); data, mime = enc.tobytes(), 'image/jpeg'
            images.append(dict(bufferView=view(data), mimeType=mime))
            textures.append(dict(sampler=0, source=len(images) - 1)); return len(textures) - 1

        used_ext = set()
        for mt in self.materials:
            ci = image(mt['img'])
            pbr = dict(baseColorTexture=dict(index=ci), metallicFactor=mt['metal'], roughnessFactor=mt['rough'])
            mat = dict(name=mt['name'], doubleSided=True, pbrMetallicRoughness=pbr)
            if mt.get('arm') is not None:
                ai = image(mt['arm'])
                pbr['metallicRoughnessTexture'] = dict(index=ai); mat['occlusionTexture'] = dict(index=ai, strength=1.0)
            if mt['normal'] is not None:
                mat['normalTexture'] = dict(index=image(mt['normal'], png=False))
            if mt['emissive'] is not None:
                col, strength = mt['emissive']
                mat['emissiveFactor'] = list(col)
                if mt.get('emissive_tex'):
                    mat['emissiveTexture'] = dict(index=ci)
                mat['extensions'] = dict(KHR_materials_emissive_strength=dict(emissiveStrength=strength)); used_ext.add('KHR_materials_emissive_strength')
            if mt.get('unlit'):
                mat.setdefault('extensions', {})['KHR_materials_unlit'] = {}; used_ext.add('KHR_materials_unlit')
            materials.append(mat)
        for m, g in sorted(self.geo.items()):
            p = np.concatenate(g['p']); n = np.concatenate(g['n']); t = np.concatenate(g['t']); i = np.concatenate(g['i'])
            p = np.stack([p[:, 0], p[:, 2], -p[:, 1]], 1).astype(np.float32)
            n = np.stack([n[:, 0], n[:, 2], -n[:, 1]], 1).astype(np.float32); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
            acc = []
            for arr, typ in ((p, 'VEC3'), (n, 'VEC3'), (t.astype(np.float32), 'VEC2')):
                a = dict(bufferView=view(arr.tobytes(), 34962), componentType=5126, count=len(arr), type=typ)
                if arr is p:
                    a['min'] = p.min(0).tolist(); a['max'] = p.max(0).tolist()
                accessors.append(a); acc.append(len(accessors) - 1)
            accessors.append(dict(bufferView=view(i.astype(np.uint32).tobytes(), 34963), componentType=5125, count=len(i), type='SCALAR'))
            meshes.append(dict(primitives=[dict(attributes=dict(POSITION=acc[0], NORMAL=acc[1], TEXCOORD_0=acc[2]), indices=len(accessors) - 1, material=m, mode=4)]))
            nodes.append(dict(mesh=len(meshes) - 1, name=self.materials[m]['name']))
        ext = {}
        if self.lights:
            defs = []
            for k, (pos, col, inten) in enumerate(self.lights):
                defs.append(dict(name=f'light{k}', type='point', color=list(col), intensity=inten))
                nodes.append(dict(name=f'light{k}', translation=[pos[0], pos[2], -pos[1]], extensions=dict(KHR_lights_punctual=dict(light=k))))
            ext['KHR_lights_punctual'] = dict(lights=defs); used_ext.add('KHR_lights_punctual')
        gltf = dict(asset=dict(version='2.0', generator='scenegen3'), scene=0,
                    scenes=[dict(name='scene', nodes=list(range(len(nodes))),
                                 extras=dict(rl_tools=dict(environment=dict(ambient=list(self.env['ambient']), background=list(self.env['background']), mode='solid'))))],
                    nodes=nodes, meshes=meshes, accessors=accessors, bufferViews=views,
                    buffers=[dict(byteLength=len(blob))], images=images, textures=textures, materials=materials,
                    samplers=[dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)])
        regions = getattr(self, 'regions', None)
        if regions:
            # hyperlux reads scenes[].extras.hssd.region_annotations (HSSD format): free-space spawn / roadmap positions
            # are only accepted inside regions whose label is not 'outdoor'. poly_loop in glTF Y-up coordinates.
            gltf['scenes'][0]['extras']['hssd'] = dict(region_annotations=[
                dict(label=r['label'], floor_height=float(r['floor']), extrusion_height=float(r['height']),
                     poly_loop=[[float(x), float(r['floor']), float(-y)] for x, y in r['polygon']]) for r in regions])
        if ext:
            gltf['extensions'] = ext
        if used_ext:
            gltf['extensionsUsed'] = sorted(used_ext)
        js = json.dumps(gltf, separators=(',', ':')).encode(); js += b' ' * ((4 - len(js) % 4) % 4)
        while len(blob) % 4:
            blob.append(0)
        with open(path, 'wb') as f:
            f.write(struct_pack_header(len(js), len(blob)))
            f.write(js_header(len(js))); f.write(js)
            f.write(bin_header(len(blob))); f.write(bytes(blob))
        return sum(len(np.concatenate(g['i'])) // 3 for g in self.geo.values())


import struct
def struct_pack_header(nj, nb):
    return struct.pack('<4sII', b'glTF', 2, 12 + 8 + nj + 8 + nb)
def js_header(nj):
    return struct.pack('<I4s', nj, b'JSON')
def bin_header(nb):
    return struct.pack('<I4s', nb, b'BIN\x00')


# ============================================================================================ props (own geometry)
class Frame2:
    """Local (u, v, z) -> world for a 90-degree-multiple yaw, so boxes stay axis-aligned."""
    def __init__(self, x, y, k):
        self.o = np.array([x, y, 0.0]); c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][k % 4]
        self.R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    def __call__(self, p):
        return self.o + self.R @ np.asarray(p, float)


def pallet(B, m, F, u0, v0, z0, lu=1.2, lv=0.8):
    """EUR-style pallet (deck boards along u, 3 stringer boards, 9 blocks, 3 bottom boards); top at z0 + 0.144."""
    bx = lambda a, b: B.abox(m, F(a), F(b), 0.6)
    for k in range(3):                                                    # bottom boards
        v = v0 + k * (lv - 0.1) / 2
        bx((u0, v, z0), (u0 + lu, v + 0.1, z0 + 0.022))
    for i in range(3):                                                    # blocks
        for k in range(3):
            u = u0 + i * (lu - 0.145) / 2; v = v0 + k * (lv - 0.1) / 2
            bx((u, v, z0 + 0.022), (u + 0.145, v + 0.1, z0 + 0.1))
    for i in range(3):                                                    # stringer boards (across, along v)
        u = u0 + i * (lu - 0.145) / 2
        bx((u, v0, z0 + 0.1), (u + 0.145, v0 + lv, z0 + 0.122))
    nb = 5
    for k in range(nb):                                                   # deck boards
        v = v0 + k * (lv - 0.12) / (nb - 1)
        bx((u0, v, z0 + 0.122), (u0 + lu, v + 0.12, z0 + 0.144))
    return z0 + 0.144


def forklift(B, M, x, y, k, rng, fork_h=0.1):
    F = Frame2(x, y, k)
    bx = lambda m, a, b: B.abox(m, F(a), F(b), 0.5)
    body, dark = M['fork_body'], M['dark']
    bx(body, (-1.0, -0.55, 0.25), (0.6, 0.55, 1.05))                       # chassis
    bx(dark, (-1.25, -0.5, 0.3), (-1.0, 0.5, 1.15))                         # counterweight
    bx(dark, (-0.6, -0.35, 1.05), (-0.1, 0.35, 1.35))                       # seat block
    for (a, b) in ((-0.9, -0.5), (-0.9, 0.45), (0.45, -0.5), (0.45, 0.45)):  # overhead guard posts
        bx(dark, (a, b, 1.05), (a + 0.05, b + 0.05, 2.15))
    bx(dark, (-0.9, -0.5, 2.1), (0.5, 0.5, 2.16))                           # guard roof
    for k2 in range(5):
        u = -0.85 + k2 * 0.3; bx(dark, (u, -0.5, 2.16), (u + 0.04, 0.5, 2.19))
    for b in (-0.4, 0.33):                                                  # mast
        bx(M['steel_dark'], (0.65, b, 0.1), (0.73, b + 0.07, 2.4))
    bx(M['steel_dark'], (0.65, -0.4, 2.3), (0.73, 0.4, 2.4))
    bx(M['steel_dark'], (0.74, -0.45, fork_h), (0.8, 0.45, fork_h + 0.45))  # carriage
    for b in (-0.35, 0.25):                                                 # forks
        bx(M['steel_dark'], (0.8, b, fork_h), (1.95, b + 0.1, fork_h + 0.045))
    for (u, v, r) in ((-0.75, -0.6, 0.25), (-0.75, 0.6, 0.25), (0.35, -0.6, 0.3), (0.35, 0.6, 0.3)):   # wheels
        c = F((u, v, r)); d = F((u, v + (0.1 if v > 0 else -0.1), r)) - c
        B.tube(M['tyre'], [c - d * 0.9, c + d * 0.9], r, seg=14, caps=True)
    bx(M['steel_dark'], (0.0, -0.08, 1.35), (0.06, 0.08, 1.6))              # steering column


def pallet_jack(B, M, x, y, k):
    F = Frame2(x, y, k)
    bx = lambda m, a, b: B.abox(m, F(a), F(b), 0.5)
    for b in (-0.27, 0.11):
        bx(M['jack'], (0.0, b, 0.05), (1.15, b + 0.16, 0.085))
    bx(M['jack'], (-0.25, -0.3, 0.05), (0.0, 0.3, 0.3))
    B.tube(M['dark'], [F((-0.15, 0, 0.3)), F((-0.45, 0, 1.15))], 0.018, seg=6)
    bx(M['dark'], (-0.5, -0.12, 1.12), (-0.42, 0.12, 1.18))


# ============================================================================================ warehouse
def asset_lib():
    out = {}
    for p in sorted((ASSETS / 'glb').glob('*.glb')):
        j = p.with_suffix('.json')
        if j.exists():
            out[p.stem] = dict(path=str(p), **json.loads(j.read_text()))
    return out


def warehouse(rng):
    lib = asset_lib()
    B = Builder3(rng)
    L, W, H = rng.uniform(30, 60), rng.uniform(20, 40), rng.uniform(8, 14)
    # ---- materials
    fl = [('concrete_floor_worn_001', 1.25, 0.85, None), ('hangar_concrete_floor', 1.9, 0.6, None), ('concrete_floor_worn_001', 1.0, 1.0, (150, 160, 155)),
          ('concrete_floor_worn_001', 1.0, 1.0, (165, 160, 150))][int(rng.choice(4, p=[0.4, 0.35, 0.12, 0.13]))]
    fbase = cc0(fl[0], 2048, fl[1], fl[2], tint=fl[3])
    floor = [B.mat(f'floor{i}', dirt_variant(rng, fbase, 1.0 + i * 0.6), 1.0) for i in range(3)]
    block = B.mat('block', cc0('concrete_block_wall', 1024, rng.uniform(1.6, 2.1), 0.6), 1.0)
    cname = str(rng.choice(['corrugated_iron_02', 'worn_corrugated_iron', 'factory_wall', 'box_profile_metal_sheet', 'corrugated_iron_02']))
    ctint = None
    if cname == 'corrugated_iron_02' and rng.random() < 0.5:
        ctint = tuple(rng.choice([(205, 205, 200), (180, 190, 200), (200, 190, 160)]).tolist())
    ct = cc0(cname, 512, 1.35 if ctint is None else 1.0, tint=ctint)              # 512 px + softened normals: less rib moire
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
    greenp = B.material('greenpaint', sg.tex_plain(rng, (60, 140, 70), 0.06), 0.6)
    rack_up = B.mat('rackup', cc0('blue_metal_plate', 1024, 1.5) if rng.random() < 0.6 else paint((40, 70, 150)), 0.6, 0.3)
    rack_bm = B.mat('rackbm', paint(tuple(rng.choice([(215, 110, 30), (220, 160, 30), (200, 60, 40)]).tolist())), 0.6, 0.2)
    wood = [B.mat(f'pallet{i}', cc0(n, 1024, g), 1.0) for i, (n, g) in enumerate([('weathered_planks', 1.8), ('wood_planks', 1.3), ('raw_plank_wall', 1.0)])]
    cb = [cc0('Cardboard002', 1024, 0.95, src='acg'), cc0('Cardboard004', 1024, 0.9, src='acg'), cc0('Cardboard001', 1024, 0.85, src='acg')]
    boxes = [B.mat(f'box{i}', cardboard(rng, cb[i % 3]), 1.0) for i in range(4)]
    wrap = B.material('wrap', sg.tex_wrap(rng), 0.3)
    signs = B.material('signs', sg.tex_signs(rng), 0.7)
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

    place = []
    def put(name, x, y, z, yaw, target=None, axis=2, s=1.0):
        a = lib.get(name)
        if a is None:
            return 0.0
        if target:
            s = target / max(1e-6, a['size'][axis])
        place.append((a['path'], (float(x), float(y), float(z)), float(yaw), float(s)))
        return s

    # ---- floor: slabs (3 dirt variants), saw-cut joints, markings
    joint = rng.uniform(5, 7)
    xs = np.append(np.arange(0, L, joint), L); ys = np.append(np.arange(0, W, joint), W)
    ftile = rng.uniform(2.5, 4.0)
    for x0, x1 in zip(xs[:-1], xs[1:]):
        for y0, y1 in zip(ys[:-1], ys[1:]):
            B.quad(floor, (x0, y0, 0), (x1 - x0, 0, 0), (0, y1 - y0, 0), ftile, rot=True)
    for x in np.arange(joint, L, joint):
        B.quad(M['dark'], (x - 0.004, 0, 0.002), (0.008, 0, 0), (0, W, 0), 2.0)
    for y in np.arange(joint, W, joint):
        B.quad(M['dark'], (0, y - 0.004, 0.002), (L, 0, 0), (0, 0.008, 0), 2.0)
    lane = rng.uniform(4, 7); lanec = yellow if rng.random() < 0.7 else whitep
    for y in (lane, W - lane):
        B.quad(lanec, (2.0, y, 0.004), (L - 4, 0, 0), (0, 0.10, 0), 1.0)
    if rng.random() < 0.6:                                                # pedestrian walkway along a short wall
        x0 = rng.choice([1.2, L - 2.7]); B.quad(greenp, (x0, 2.0, 0.003), (1.5, 0, 0), (0, W - 4, 0), 1.0)
        for x in (x0, x0 + 1.42):
            B.quad(whitep, (x, 2.0, 0.004), (0.08, 0, 0), (0, W - 4, 0), 1.0)
    for _ in range(int(rng.integers(3, 8))):                              # floor-marked bays near the walls
        bw, bd = rng.uniform(2, 4), rng.uniform(1.5, 2.5); x = rng.uniform(2, L - bw - 2)
        y = rng.choice([lane - bd - 0.3, W - lane + 0.3])
        for (a, b, c) in (((x, y), (bw, 0), (0, 0.07)), ((x, y + bd), (bw, 0), (0, 0.07)), ((x, y), (0.07, 0), (0, bd)), ((x + bw, y), (0.07, 0), (0, bd))):
            B.quad(lanec, (a[0], a[1], 0.004), (b[0], b[1], 0), (c[0], c[1], 0), 1.0)
    for _ in range(int(rng.integers(1, 4))):
        x, y = rng.uniform(3, L - 6), rng.choice([rng.uniform(1, 3), rng.uniform(W - 5, W - 3)])
        B.quad(safety, (x, y, 0.004), (rng.uniform(1.5, 3), 0, 0), (0, rng.uniform(1.5, 2.5), 0), 1.0)

    # ---- walls: block to hb, cladding above (ribs vertical: no UV rotation), girts, wall columns
    hb = rng.uniform(1.5, 2.8)
    walls = (((0, 0, 0), (L, 0, 0)), ((L, 0, 0), (0, W, 0)), ((L, W, 0), (-L, 0, 0)), ((0, W, 0), (0, -W, 0)))
    for c, e in walls:
        c, e = np.array(c, float), np.array(e, float); n_ = max(1, int(round(np.linalg.norm(e) / 4.0)))
        for i in range(n_):
            B.quad(block, c + e * i / n_, e / n_, (0, 0, hb), 2.0)
            B.quad(clad, c + e * i / n_ + (0, 0, hb), e / n_, (0, 0, H - hb), 3.0)
        nrm = np.cross((0, 0, 1.0), e / np.linalg.norm(e))
        for z in np.arange(hb + 1.8, H - 0.5, rng.uniform(1.8, 2.4)):
            B.beam(steel, c + nrm * 0.08 + (0, 0, z), c + e + nrm * 0.08 + (0, 0, z), 0.12, 0.2)
    bay = rng.uniform(6, 9)
    for x in np.arange(bay, L - 1, bay):
        for y in (0.25, W - 0.25):
            B.ibeam(steel, (x, y, 0), H, 0.4, 0.03, 'x')
    # ---- interior columns, trusses, purlins, roof
    sy = rng.uniform(10, 14); ycols = np.arange(sy, W - 2, sy)
    for x in np.arange(bay, L - 1, bay):
        for y in ycols:
            B.ibeam(steel, (x, y, 0), H, rng.uniform(0.35, 0.5), 0.03, rng.choice(['x', 'y']))
            B.box(safety, (x - 0.32, y - 0.32, 0), (x + 0.32, y + 0.32, 1.2))
        zb, zt = H - 1.6, H - 0.15
        B.beam(truss, (x, 0, zb), (x, W, zb), 0.12, 0.12); B.beam(truss, (x, 0, zt), (x, W, zt), 0.14, 0.14)
        n = int(W / 1.6)
        for k in range(n):
            y0, y1 = k * W / n, (k + 1) * W / n
            B.beam(truss, (x, y0, zb), (x, y1, zt), 0.06, 0.06) if k % 2 == 0 else B.beam(truss, (x, y0, zt), (x, y1, zb), 0.06, 0.06)
            if k > 0:
                B.beam(truss, (x, y0, zb), (x, y0, zt), 0.05, 0.05)
    for y in np.arange(1.5, W, rng.uniform(1.5, 2.2)):
        B.beam(galv, (0, y, H - 0.08), (L, y, H - 0.08), 0.06, 0.15)
    B.patches([roofdeck], (0, 0, H), (0, W, 0), (L, 0, 0), 8.0, 2.4)
    # sprinkler mains, conduits, cable tray along a wall
    for y in np.arange(3, W, rng.uniform(3.5, 5)):
        B.tube(sprink, [(0.5, y, H - 0.8), (L - 0.5, y, H - 0.8)], 0.035, seg=6)
    zc = rng.uniform(2.8, 3.5)
    B.tube(galv, [(0.06, 0.5, zc), (0.06, W - 0.5, zc)], 0.025, seg=6)
    ytray = rng.choice([0.45, W - 0.45]); ztray = H - rng.uniform(2.6, 3.4)
    B.abox(galv, (0.5, ytray - 0.15, ztray), (L - 0.5, ytray + 0.15, ztray + 0.012))
    for s_ in (-0.15, 0.15):
        B.abox(galv, (0.5, ytray + s_ - 0.006, ztray), (L - 0.5, ytray + s_ + 0.006, ztray + 0.08))
    # round ventilation duct with hangers along the other long wall
    if rng.random() < 0.75:
        yd = W - 1.3 if ytray < W / 2 else 1.3; zd = H - rng.uniform(2.2, 3.0); rd = rng.uniform(0.25, 0.4)
        B.tube(galv, [(0.5, yd, zd), (L - 0.5, yd, zd)], rd, seg=16, tile=1.0)
        for x in np.arange(2.0, L - 1, 3.0):
            B.tube(galv, [(x, yd, zd - rd - 0.03), (x, yd, zd)], rd + 0.03, seg=16)
            B.tube(M['steel_dark'], [(x, yd, zd + rd), (x, yd, H - 0.08)], 0.01, seg=4)
        for x in np.arange(4.0, L - 2, 6.0):                              # diffuser outlets
            B.tube(galv, [(x, yd, zd - rd), (x, yd, zd - rd - 0.25)], rd * 0.6, seg=12, caps=True)

    # ---- lighting scheme
    scheme = str(rng.choice(['lamps', 'daylight', 'mixed'], p=[0.4, 0.3, 0.3]))
    lx, ly = rng.uniform(7, 10), rng.uniform(7, 10)
    lamps = [(x, y) for x in np.arange(lx / 2, L, lx) for y in np.arange(ly / 2, W, ly)]
    zl = H - rng.uniform(1.8, 2.5)
    E = rng.uniform(30, 55) * (zl / 8.0) ** 2 * len(lamps)               # total lamp power as in v2
    warm = np.array(rng.choice([(1.0, 0.92, 0.80), (1.0, 0.98, 0.95), (0.95, 0.97, 1.0)]))
    lamp_kind = str(rng.choice(['pendant', 'strip', 'cone']))
    n_sky = 0
    lamps_on = scheme != 'daylight'
    max_lamp_lights = {'lamps': 24, 'mixed': 14, 'daylight': 0}[scheme]
    on = set(rng.permutation(len(lamps))[:max_lamp_lights].tolist())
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
    # skylights: strips along the ridge; daylight enters as point lights under them
    sky = []
    if scheme != 'lamps' or rng.random() < 0.3:
        for x in np.arange(bay / 2, L - 2, bay * (1 if scheme == 'daylight' else 2)):
            if rng.random() < 0.85:
                B.quad(sky_light, (x - 1.0, W / 2 - 3, H - 0.02), (2.0, 0, 0), (0, 6, 0), 2.0); sky.append(x)
    if scheme != 'lamps' and sky:
        sun = np.array([1.0, 0.98, 0.95]) if rng.random() < 0.5 else np.array([0.92, 0.96, 1.0])
        P = E * {'daylight': rng.uniform(0.9, 1.3), 'mixed': rng.uniform(0.4, 0.6)}[scheme]
        n_sky_l = min(len(sky), 24 - len(B.lights))
        for x in sky[:n_sky_l]:
            B.light((x, W / 2, H - 0.6), sun, P / n_sky_l)
    # roller doors (open ones show the outside panorama + daylight comes in), high windows
    doors = []
    p_open = {'lamps': 0.0, 'daylight': 0.6, 'mixed': 0.35}[scheme]
    for _ in range(int(rng.integers(2, 6))):
        x = rng.uniform(3, L - 8); w = rng.uniform(3.5, 5); h = rng.uniform(4, 5.5)
        if any(abs(x - d[0]) < 6 for d in doors):
            continue
        frac = rng.uniform(0.6, 1.0) if rng.random() < p_open else 0.0
        doors.append((x, w, h, frac))
        if frac > 0:
            B.quad(outside, (x, -0.6, 0), (w, 0, 0), (0, 0, h * frac), 1.0)     # set back: depth through the opening
            B.quad(M['dark'], (x, -0.6, 0), (0, 0.6, 0), (0, 0, h), 1.0); B.quad(M['dark'], (x + w, -0.6, 0), (0, 0.6, 0), (0, 0, h), 1.0)
            B.quad(floor[0], (x, -0.6, 0.001), (w, 0, 0), (0, 0.6, 0), 2.0)
            if len(B.lights) < 24:
                B.light((x + w / 2, -4.0, 3.0), (1.0, 0.98, 0.95), E * rng.uniform(0.06, 0.12))
        B.quad(door, (x, 0.03, h * frac), (w, 0, 0), (0, 0, h * (1 - frac) + 0.001), 1.6)
        B.box(safety, (x - 0.15, 0.03, 0), (x, 0.3, 1.2)); B.box(safety, (x + w, 0.03, 0), (x + w + 0.15, 0.3, 1.2))
        B.abox(M['steel_dark'], (x - 0.1, 0.03, h), (x + w + 0.1, 0.5, h + 0.5))            # roller box
    for x in np.arange(2, L - 3, rng.uniform(4, 8)):
        B.quad(window, (x, W - 0.03, H - 2.8), (2.4, 0, 0), (0, 0, 1.1), 1.0)
        B.abox(M['steel_dark'], (x - 0.04, W - 0.08, H - 2.84), (x + 2.44, W - 0.02, H - 2.8))
        B.abox(M['steel_dark'], (x - 0.04, W - 0.08, H - 1.7), (x + 2.44, W - 0.02, H - 1.66))
    for _ in range(int(rng.integers(4, 9))):
        wall = rng.integers(0, 4); s = rng.uniform(0.6, 1.2)
        if wall < 2:
            x = rng.uniform(1, L - 2); y = 0.04 if wall == 0 else W - 0.04
            B.quad(signs, (x, y, rng.uniform(2.0, 3.5)), (s, 0, 0), (0, 0, s * 0.6), 2.0)
        else:
            y = rng.uniform(1, W - 2); x = 0.04 if wall == 2 else L - 0.04
            B.quad(signs, (x, y, rng.uniform(2.0, 3.5)), (0, s, 0), (0, 0, s * 0.6), 2.0)

    # ---- pallet loads
    def load(x0, y0, z0, lu, lv, kind):
        """Pallet + load with footprint (x0..x0+lu, y0..y0+lv) on z0; kind in boxes/wrap/barrels/crates/plastic/empty."""
        F = Frame2(0, 0, 0)
        top = pallet(B, wood, F, x0, y0, z0, lu, lv) if kind != 'none' else z0
        if kind == 'boxes':
            nu, nv, nz = int(rng.integers(2, 4)), int(rng.integers(2, 3)), int(rng.integers(1, 4))
            bu, bv, bh = lu / nu, lv / nv, rng.uniform(0.25, 0.45)
            for iz in range(nz):
                for iu in range(nu):
                    for iv in range(nv):
                        if iz == nz - 1 and rng.random() < 0.25:
                            continue
                        j = rng.uniform(-0.015, 0.015, 2)
                        B.box(boxes, (x0 + iu * bu + 0.01 + j[0], y0 + iv * bv + 0.01 + j[1], top + iz * bh), (x0 + (iu + 1) * bu - 0.01 + j[0], y0 + (iv + 1) * bv - 0.01 + j[1], top + (iz + 1) * bh - 0.002), 0.5)
        elif kind == 'wrap':
            B.box(wrap, (x0 + 0.03, y0 + 0.03, top), (x0 + lu - 0.03, y0 + lv - 0.03, top + rng.uniform(0.6, 1.3)), 1.0)
        elif kind == 'barrels':
            name = str(rng.choice(['Barrel_01', 'Barrel_02', 'barrel_03']))
            for iu in range(2):
                for iv in range(2 if lv > 0.9 else 1):
                    put(name, x0 + (iu + 0.5) * lu / 2, y0 + (iv + 0.5) * lv / (2 if lv > 0.9 else 1), top, rng.uniform(0, 6.28), target=0.56, axis=0)
        elif kind == 'crates':
            name = str(rng.choice(['wooden_military_crate', 'wooden_crate_02', 'wooden_crate_01']))
            a = lib.get(name)
            if a:
                s = min(lu / a['size'][0], lv / a['size'][1]) * 0.95
                z = top
                for _ in range(int(rng.integers(1, 3))):
                    put(name, x0 + lu / 2, y0 + lv / 2, z, 0.0, s=s); z += a['size'][2] * s
        elif kind == 'plastic':
            name = str(rng.choice(['plastic_crate_01', 'plastic_crate_03', 'industrial_pastic_container']))
            a = lib.get(name)
            if a:
                nu, nv = max(1, int(lu / a['size'][0])), max(1, int(lv / a['size'][1]))
                for iz in range(int(rng.integers(1, 4))):
                    for iu in range(nu):
                        for iv in range(nv):
                            put(name, x0 + (iu + 0.5) * lu / nu, y0 + (iv + 0.5) * lv / nv, top + iz * a['size'][2], 0.0)
    kinds = ['boxes', 'wrap', 'barrels', 'crates', 'plastic', 'empty']
    kp = rng.dirichlet(np.ones(len(kinds)) * 1.5) * 0.6 + np.array([0.15, 0.1, 0.03, 0.05, 0.03, 0.04]); kp /= kp.sum()

    # ---- pallet racks along 1-2 long walls (centre stays empty)
    for y0, sgn in [(0.6, 1), (W - 0.6, -1)][:int(rng.integers(1, 3))]:
        depth = 1.1; xa = rng.uniform(2, 6); xb = L - rng.uniform(2, 6); levels = np.arange(0, min(H - 3, 7.5), rng.uniform(1.6, 2.0))
        top_z = levels[-1] + 1.4
        for x in np.arange(xa, xb + 0.01, 2.7):
            for dy in (0, depth):
                B.box(rack_up, (x - 0.05, y0 + sgn * dy - 0.04, 0), (x + 0.05, y0 + sgn * dy + 0.04, top_z))
            zz = np.linspace(0.15, top_z - 0.2, max(3, int(top_z / 1.0)))           # frame bracing (zig-zag in depth)
            for k in range(len(zz) - 1):
                a_, b_ = (0, depth) if k % 2 == 0 else (depth, 0)
                B.beam(rack_up, (x, y0 + sgn * a_, zz[k]), (x, y0 + sgn * b_, zz[k + 1]), 0.03, 0.03)
            B.beam(rack_up, (x, y0, 0.15), (x, y0 + sgn * depth, 0.15), 0.03, 0.05)
            if rng.random() < 0.5:                                                    # upright protector
                B.box(yellow, (x - 0.09, y0 + sgn * depth - 0.1, 0), (x + 0.09, y0 + sgn * depth + 0.1, 0.4))
        for z in levels[1:]:
            for dy in (0, depth):
                B.beam(rack_bm, (xa, y0 + sgn * dy, z), (xb, y0 + sgn * dy, z), 0.05, 0.12)
        for x in np.arange(xa, xb - 2.6, 2.7):
            for z in levels:
                for k in range(2):
                    kind = str(rng.choice(kinds, p=kp))
                    if kind == 'empty':
                        continue
                    x0 = x + 0.12 + k * 1.25; ya = y0 + sgn * 0.0; yb = y0 + sgn * depth
                    load(x0, min(ya, yb) - 0.05, z + 0.06, 1.2, 1.2 if depth > 1.0 else 0.8, kind if rng.random() < 0.9 else 'none')
    # ---- floor clutter near the walls (inside the lane strip), keeps the centre open
    def wall_spot(margin_lo=1.3, margin_hi=3.2):
        side = rng.integers(0, 4)
        if side == 0:
            return rng.uniform(1.5, L - 1.5), rng.uniform(margin_lo, margin_hi), 0
        if side == 1:
            return rng.uniform(1.5, L - 1.5), W - rng.uniform(margin_lo, margin_hi), 2
        if side == 2:
            return rng.uniform(margin_lo, margin_hi), rng.uniform(1.5, W - 1.5), 1
        return L - rng.uniform(margin_lo, margin_hi), rng.uniform(1.5, W - 1.5), 3
    for _ in range(int(rng.integers(4, 12))):                                       # pallets on the floor
        x, y, _k = wall_spot(2.0, 3.6)
        kind = str(rng.choice(kinds[:-1], p=kp[:-1] / kp[:-1].sum()))
        load(x, y, 0.0, 1.2, 0.8, kind)
        if rng.random() < 0.3:
            load(x + 1.3, y, 0.0, 1.2, 0.8, 'none' if rng.random() < 0.5 else kind)
    for _ in range(int(rng.integers(1, 3))):                                        # pallet stacks (empty)
        x, y, _k = wall_spot(1.4, 3.0); z = 0.0
        for _ in range(int(rng.integers(3, 12))):
            z = pallet(B, wood, Frame2(0, 0, 0), x + rng.uniform(-0.02, 0.02), y + rng.uniform(-0.02, 0.02), z)
    for _ in range(int(rng.integers(1, 3))):                                        # forklifts / pallet jacks
        x, y, k = wall_spot(2.2, 3.5)
        forklift(B, M, x, y, int(rng.integers(0, 4)), rng, rng.uniform(0.05, 0.3))
    for _ in range(int(rng.integers(0, 3))):
        x, y, k = wall_spot(1.4, 3.0); pallet_jack(B, M, x, y, int(rng.integers(0, 4)))
    props = [('hand_truck', 1.4, 2, 0.6), ('tool_cart', 0.97, 2, 0.6), ('industrial_storage_cart', 1.38, 2, 0.5), ('portable_welding_cart', 1.56, 2, 0.3),
             ('portable_generator', 0.58, 2, 0.3), ('metal_trash_can', 0.91, 2, 0.4), ('propane_tank', 0.55, 2, 0.3), ('small_lpg_tank', 0.64, 2, 0.3),
             ('WetFloorSign_01', 0.63, 2, 0.3), ('wooden_ladder', 1.33, 2, 0.3), ('metal_tool_chest', 0.65, 2, 0.3), ('metal_jerrycan', 0.46, 2, 0.3),
             ('worn_metal_rack', 1.9, 2, 0.4), ('steel_frame_shelves_01', 2.14, 2, 0.4), ('Barrel_01', 0.88, 2, 0.5), ('barrel_03', 0.93, 2, 0.4),
             ('cardboard_box_01', 0.34, 2, 0.5), ('wooden_crate_02', 0.46, 2, 0.4)]
    for _ in range(int(rng.integers(10, 24))):
        name, h, ax, p_ = props[rng.integers(len(props))]
        if rng.random() > p_ + 0.4:
            continue
        x, y, k = wall_spot(0.6, 2.2)
        yaw = k * np.pi / 2 + rng.normal(0, 0.15)
        s = put(name, x, y, 0.0, yaw, target=h, axis=2)
        if name in ('Barrel_01', 'barrel_03', 'old_tyre') and rng.random() < 0.6:   # small groups
            for _ in range(int(rng.integers(1, 4))):
                put(name, x + rng.uniform(-0.8, 0.8), y + rng.uniform(-0.8, 0.8), 0.0, rng.uniform(0, 6.28), target=h, axis=2)
    for _ in range(int(rng.integers(0, 3))):                                        # tyre stacks
        x, y, k = wall_spot(0.8, 2.0)
        for i in range(int(rng.integers(2, 6))):
            put('old_tyre', x, y, i * 0.16, rng.uniform(0, 6.28), target=0.6, axis=0)
            if place:
                place[-1] = (place[-1][0], place[-1][1], place[-1][2], place[-1][3])
    # wall equipment: extinguishers by the wall columns, electric boxes, fire alarms
    wall_cols = [(x, 0.25, 0) for x in np.arange(bay, L - 1, bay)] + [(x, W - 0.25, 2) for x in np.arange(bay, L - 1, bay)]
    for (x, y, k) in wall_cols:
        if rng.random() < 0.45:
            yy = y + (0.35 if k == 0 else -0.35)
            put('korean_fire_extinguisher_01', x + 0.45, yy, 0.0 if rng.random() < 0.5 else 0.8, k * np.pi / 2, target=0.66, axis=2)
            B.quad(M['jack'], (x + 0.25, y + (0.2 if k == 0 else -0.2), 1.6), (0.4, 0, 0), (0, 0, 0.4), 1.0)
        if rng.random() < 0.25:
            put('fire_alarm', x - 0.5, y + (0.2 if k == 0 else -0.2), 1.4, k * np.pi / 2, target=0.14, axis=2)
    for _ in range(int(rng.integers(1, 4))):
        x = rng.uniform(2, L - 2); k = int(rng.integers(0, 2)); y = 0.25 if k == 0 else W - 0.25
        if rng.random() < 0.5:
            put('utility_box_01', x, y, 0.0, (0 if k == 0 else 2) * np.pi / 2, target=1.12, axis=2)
        else:
            put('power_box_01', x, y, rng.uniform(1.2, 1.8), (0 if k == 0 else 2) * np.pi / 2, target=0.5, axis=2)
            B.tube(galv, [(x, y, rng.uniform(1.7, 2.2)), (x, y, zc)], 0.02, seg=6)
    for _ in range(int(rng.integers(3, 8))):                                        # bollards
        x = rng.uniform(2, L - 2); y = rng.choice([lane - 0.5, W - lane + 0.5])
        B.tube(yellow, [(x, y, 0), (x, y, 1.1)], 0.08, seg=10, caps=True)

    amb = {'lamps': rng.uniform(0.10, 0.17), 'daylight': rng.uniform(0.2, 0.28), 'mixed': rng.uniform(0.14, 0.22)}[scheme]
    tint = np.array([1.0, 1.0, 1.0]) if scheme == 'lamps' else np.array([0.95, 0.98, 1.05])
    B.env = dict(background=(0.85, 0.87, 0.9), ambient=tuple((amb * tint).tolist()))
    info = dict(kind='warehouse3', size=[round(L, 1), round(W, 1), round(H, 1)], scheme=scheme, lamp_kind=lamp_kind, floor=fl[0], clad=cname,
                lamps=len(lamps), lights=len(B.lights), skylights=len(sky), open_doors=sum(1 for d in doors if d[3] > 0), props=len(place))
    return B, place, info


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--count', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--force', action='store_true')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    import time
    for k in range(a.count):
        path = out / f'warehouse3-{a.seed:03d}-{k:03d}.glb'
        if path.exists() and not a.force:
            print('exists', path); continue
        t0 = time.time()
        rng = np.random.default_rng(a.seed * 1000 + k + 3331)
        B, place, info = warehouse(rng)
        tmp = out / f'.base-{a.seed:03d}-{k:03d}.glb'; tmp2 = out / f'.tmp-{a.seed:03d}-{k:03d}.glb'
        base_tris = B.write(tmp)
        merge(str(tmp), str(tmp2), place); tmp.unlink()
        import os
        os.replace(tmp2, path)
        lib = asset_lib(); by_path = {v['path']: v['tris'] for v in lib.values()}
        at = int(sum(by_path.get(p[0], 0) for p in place))
        info.update(tris_base=base_tris, tris_assets=at, tris_total=base_tris + at, seconds=round(time.time() - t0, 1))
        print(path, json.dumps(info), f'{(base_tris + at) / 1e6:.2f} M tris', f'{path.stat().st_size / 1e6:.1f} MB', flush=True)
