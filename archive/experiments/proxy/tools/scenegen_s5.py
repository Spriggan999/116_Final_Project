"""s5 proxy copy (wider size/density ranges). Procedural scenes for the local HyperDrone/hyperlux simulator: large empty warehouses and forests.
with PNG textures, rl_tools environment extras like the ProcTHOR scenes).

    python scenegen.py OUT_DIR --kind warehouse|forest --count N --seed S
"""
import argparse, io, json, struct
from pathlib import Path
import numpy as np
import cv2
from PIL import Image


# ----------------------------------------------------------------------------------------------- textures
def fractal(rng, size=512, octaves=6, base=4, persistence=0.55):
    """Tileable-ish fractal value noise in [0, 1]."""
    out = np.zeros((size, size), np.float32); amp = 1.0; total = 0.0
    for o in range(octaves):
        n = base * 2 ** o
        g = rng.random((n, n)).astype(np.float32)
        g = np.concatenate([g, g[:1]], 0); g = np.concatenate([g, g[:, :1]], 1)          # wrap for tiling
        up = cv2.resize(g, (size + size // n, size + size // n), interpolation=cv2.INTER_CUBIC)[:size, :size]
        out += amp * up; total += amp; amp *= persistence
    out /= total
    return (out - out.min()) / (out.max() - out.min() + 1e-6)


def colorize(gray, c0, c1):
    c0, c1 = np.array(c0, np.float32), np.array(c1, np.float32)
    return gray[..., None] * (c1 - c0) + c0


def tex_concrete(rng):
    n = fractal(rng, octaves=7, base=4); fine = fractal(rng, octaves=3, base=64)
    img = colorize(0.75 * n + 0.25 * fine, (95, 95, 92), (175, 172, 165))
    for _ in range(rng.integers(3, 9)):                                                    # stains
        cx, cy, r = rng.integers(0, 512, 2).tolist() + [int(rng.integers(20, 90))]
        mask = np.zeros((512, 512), np.float32); cv2.circle(mask, (cx, cy), r, 1.0, -1); mask = cv2.GaussianBlur(mask, (0, 0), r / 2)
        img *= (1 - 0.25 * mask[..., None])
    for _ in range(rng.integers(2, 6)):                                                    # cracks / joints
        p = rng.integers(0, 512, 2)
        for _ in range(30):
            q = np.clip(p + rng.integers(-20, 21, 2), 0, 511); cv2.line(img, tuple(int(v) for v in p), tuple(int(v) for v in q), (60, 60, 58), 1); p = q
    return img


def tex_corrugated(rng):
    x = np.arange(512, dtype=np.float32)
    period = rng.integers(10, 22)
    stripes = 0.5 + 0.5 * np.sin(2 * np.pi * x / period)[None, :].repeat(512, 0)
    n = fractal(rng, octaves=5, base=8)
    base = rng.choice([(140, 150, 160), (170, 168, 160), (120, 130, 150), (160, 140, 110)])
    img = colorize(0.6 * stripes + 0.4 * n, tuple(0.6 * np.array(base)), tuple(1.15 * np.array(base)))
    for y in range(0, 512, int(rng.integers(120, 260))):                                     # panel seams
        img[y:y + 2] *= 0.6
    return np.clip(img, 0, 255)


def tex_steel(rng, color=None):
    color = color or tuple(rng.choice([(70, 72, 78), (190, 110, 40), (60, 90, 140), (200, 170, 40)]))
    n = fractal(rng, octaves=6, base=8)
    return colorize(n, tuple(0.65 * np.array(color)), tuple(1.2 * np.array(color)))


def tex_cardboard(rng):
    n = fractal(rng, octaves=6, base=8)
    img = colorize(n, (120, 85, 50), (190, 150, 100))
    img[240:272] = (170, 150, 120)                                                          # tape
    cv2.putText(img, rng.choice(["FRAGILE", "THIS SIDE UP", "LOT 42", "B-17"]), (60, 400), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (40, 30, 20), 4)
    return img


def tex_grass(rng):
    n = fractal(rng, octaves=7, base=4); blades = fractal(rng, octaves=2, base=128)
    g = 0.55 * n + 0.45 * blades
    img = colorize(g, (40, 60, 25), (110, 140, 60))
    dirt = fractal(rng, octaves=5, base=4) > 0.62
    img[dirt] = colorize(fractal(rng, octaves=4, base=32), (70, 55, 35), (130, 105, 70))[dirt]
    leaves = rng.random((512, 512)) > 0.985
    img[cv2.dilate(leaves.astype(np.uint8), np.ones((3, 3))) > 0] = (150, 110, 50)
    return img


def tex_bark(rng):
    n = fractal(rng, octaves=6, base=4)
    streak = cv2.resize(rng.random((8, 512)).astype(np.float32), (512, 512), interpolation=cv2.INTER_CUBIC)  # vertical streaks
    g = 0.5 * n + 0.5 * streak
    return colorize(np.clip(g, 0, 1), (45, 32, 22), (125, 95, 70))


def tex_leaves(rng):
    n = fractal(rng, octaves=7, base=8); blobs = fractal(rng, octaves=3, base=64)
    return colorize(0.5 * n + 0.5 * blobs, (25, 55, 20), (95, 150, 55))


def tex_rock(rng):
    return colorize(fractal(rng, octaves=7, base=4), (80, 80, 78), (165, 160, 150))


def tex_plain(rng, color, amp=0.15):
    n = fractal(rng, octaves=4, base=8)
    return colorize(n, tuple((1 - amp) * np.array(color)), tuple((1 + amp) * np.array(color)))


# ----------------------------------------------------------------------------------------------- geometry
class Builder:
    """Accumulates triangles per material (Z-up, metres); write() converts to glTF Y-up."""
    def __init__(self):
        self.materials = []          # (name, rgb uint8 image, roughness)
        self.geo = {}                # material index -> lists

    def material(self, name, img, roughness=0.8):
        self.materials.append((name, np.clip(img, 0, 255).astype(np.uint8), roughness))
        return len(self.materials) - 1

    def add(self, m, pos, nrm, uv, idx):
        g = self.geo.setdefault(m, dict(p=[], n=[], t=[], i=[], count=0))
        g['i'].append(np.asarray(idx, np.uint32) + g['count'])
        g['p'].append(np.asarray(pos, np.float32)); g['n'].append(np.asarray(nrm, np.float32)); g['t'].append(np.asarray(uv, np.float32))
        g['count'] += len(pos)

    def quad(self, m, corner, ea, eb, tile=1.0):
        """Parallelogram corner + s ea + t eb; UV in metres / tile."""
        corner, ea, eb = map(np.asarray, (corner, ea, eb))
        p = np.array([corner, corner + ea, corner + ea + eb, corner + eb], np.float32)
        nrm = np.cross(ea, eb); nrm = nrm / (np.linalg.norm(nrm) + 1e-9)
        la, lb = np.linalg.norm(ea) / tile, np.linalg.norm(eb) / tile
        self.add(m, p, np.repeat(nrm[None], 4, 0), [[0, 0], [la, 0], [la, lb], [0, lb]], [0, 1, 2, 0, 2, 3])

    def box(self, m, lo, hi, tile=1.0):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float); d = hi - lo
        X, Y, Z = np.array([d[0], 0, 0]), np.array([0, d[1], 0]), np.array([0, 0, d[2]])
        self.quad(m, lo, Y, X, tile); self.quad(m, lo + Z, X, Y, tile)                          # bottom, top
        self.quad(m, lo, X, Z, tile); self.quad(m, lo + Y, Z, X, tile)                          # -y, +y
        self.quad(m, lo, Z, Y, tile); self.quad(m, lo + X, Y, Z, tile)                          # -x, +x

    def cylinder(self, m, base, radius, height, seg=10, tile=1.0, top_radius=None):
        top_radius = radius if top_radius is None else top_radius
        a = np.linspace(0, 2 * np.pi, seg + 1)
        pos, nrm, uv, idx = [], [], [], []
        for k, ang in enumerate(a):
            c, s = np.cos(ang), np.sin(ang)
            pos += [[base[0] + radius * c, base[1] + radius * s, base[2]], [base[0] + top_radius * c, base[1] + top_radius * s, base[2] + height]]
            nrm += [[c, s, 0.3], [c, s, 0.3]]
            u = k / seg * 2 * np.pi * radius / tile
            uv += [[u, 0], [u, height / tile]]
        for k in range(seg):
            i = 2 * k; idx += [i, i + 2, i + 3, i, i + 3, i + 1]
        self.add(m, pos, nrm, uv, idx)

    def blob(self, m, center, radii, seg=10, rng=None, tile=1.0):
        """Lumpy ellipsoid (canopy, bush, rock)."""
        th = np.linspace(0, np.pi, seg // 2 + 1); ph = np.linspace(0, 2 * np.pi, seg + 1)
        T, P = np.meshgrid(th, ph, indexing='ij')
        d = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1)
        bump = 1.0 + (0.18 * (rng.random(T.shape) - 0.5) if rng is not None else 0)
        bump[:, -1] = bump[:, 0]
        pos = np.asarray(center) + d * np.asarray(radii) * bump[..., None]
        uv = np.stack([P / (2 * np.pi) * 2 * np.pi * radii[0] / tile, T / np.pi * np.pi * radii[2] / tile], -1)
        R, C = T.shape
        idx = []
        for i in range(R - 1):
            for j in range(C - 1):
                a, b, c, e = i * C + j, i * C + j + 1, (i + 1) * C + j + 1, (i + 1) * C + j
                idx += [a, b, c, a, c, e]
        self.add(m, pos.reshape(-1, 3), d.reshape(-1, 3), uv.reshape(-1, 2), idx)

    def heightfield(self, m, x0, y0, sx, sy, h, tile=1.0):
        ny, nx = h.shape
        xs, ys = np.linspace(x0, x0 + sx, nx), np.linspace(y0, y0 + sy, ny)
        X, Y = np.meshgrid(xs, ys)
        pos = np.stack([X, Y, h], -1).reshape(-1, 3)
        gy, gx = np.gradient(h, sy / (ny - 1), sx / (nx - 1))
        nrm = np.stack([-gx, -gy, np.ones_like(h)], -1); nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
        uv = np.stack([X / tile, Y / tile], -1).reshape(-1, 2)
        idx = []
        for i in range(ny - 1):
            for j in range(nx - 1):
                a, b, c, e = i * nx + j, i * nx + j + 1, (i + 1) * nx + j + 1, (i + 1) * nx + j
                idx += [a, b, c, a, c, e]
        self.add(m, pos, nrm.reshape(-1, 3), uv, idx)

    # ------------------------------------------------------------------------------------------ GLB
    def write(self, path, background=(0.0, 0.0, 0.0), ambient=(0.6, 0.6, 0.6)):
        blob = bytearray(); views, accessors, meshes, nodes, images, textures, materials = [], [], [], [], [], [], []

        def view(data, target=None):
            while len(blob) % 4:
                blob.append(0)
            v = dict(buffer=0, byteOffset=len(blob), byteLength=len(data))
            if target:
                v['target'] = target
            blob.extend(data); views.append(v); return len(views) - 1

        for k, (name, img, rough) in enumerate(self.materials):
            buf = io.BytesIO(); Image.fromarray(img).save(buf, format='PNG')
            images.append(dict(bufferView=view(buf.getvalue()), mimeType='image/png'))
            textures.append(dict(sampler=0, source=k))
            materials.append(dict(name=name, doubleSided=True, pbrMetallicRoughness=dict(baseColorTexture=dict(index=k), metallicFactor=0.0, roughnessFactor=rough)))
        for m, g in self.geo.items():
            p = np.concatenate(g['p']); n = np.concatenate(g['n']); t = np.concatenate(g['t']); i = np.concatenate(g['i'])
            p = np.stack([p[:, 0], p[:, 2], -p[:, 1]], 1).astype(np.float32)                     # Z-up -> glTF Y-up
            n = np.stack([n[:, 0], n[:, 2], -n[:, 1]], 1).astype(np.float32)
            n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
            acc = []
            for arr, typ, tgt in ((p, 'VEC3', 34962), (n, 'VEC3', 34962), (t.astype(np.float32), 'VEC2', 34962)):
                a = dict(bufferView=view(arr.tobytes(), tgt), componentType=5126, count=len(arr), type=typ)
                if typ == 'VEC3' and arr is p:
                    a['min'] = p.min(0).tolist(); a['max'] = p.max(0).tolist()
                accessors.append(a); acc.append(len(accessors) - 1)
            accessors.append(dict(bufferView=view(i.astype(np.uint32).tobytes(), 34963), componentType=5125, count=len(i), type='SCALAR'))
            meshes.append(dict(primitives=[dict(attributes=dict(POSITION=acc[0], NORMAL=acc[1], TEXCOORD_0=acc[2]), indices=len(accessors) - 1, material=m, mode=4)]))
            nodes.append(dict(mesh=len(meshes) - 1, name=self.materials[m][0]))
        gltf = dict(asset=dict(version='2.0', generator='scenegen'), scene=0,
                    scenes=[dict(name='scene', nodes=list(range(len(nodes))),
                                 extras=dict(rl_tools=dict(environment=dict(ambient=list(ambient), background=list(background), mode='solid'))))],
                    nodes=nodes, meshes=meshes, accessors=accessors, bufferViews=views,
                    buffers=[dict(byteLength=len(blob))], images=images, textures=textures, materials=materials,
                    samplers=[dict(magFilter=9729, minFilter=9985, wrapS=10497, wrapT=10497)])
        js = json.dumps(gltf, separators=(',', ':')).encode()
        js += b' ' * ((4 - len(js) % 4) % 4)
        while len(blob) % 4:
            blob.append(0)
        total = 12 + 8 + len(js) + 8 + len(blob)
        with open(path, 'wb') as f:
            f.write(struct.pack('<4sII', b'glTF', 2, total))
            f.write(struct.pack('<I4s', len(js), b'JSON')); f.write(js)
            f.write(struct.pack('<I4s', len(blob), b'BIN\x00')); f.write(bytes(blob))


# ----------------------------------------------------------------------------------------------- scenes
def warehouse(rng):
    B = Builder()
    L, W, H = rng.uniform(25, 90), rng.uniform(18, 55), rng.uniform(7, 16)   # s5: wider size range
    import os
    EMPTY = os.environ.get('S5_EMPTY') == '1'   # s5: 'large empty warehouse' variant: bigger hall, no columns, no pallets
    if EMPTY:
        L, W = L * 1.3, W * 1.3
    if os.environ.get('S5_HUGE') == '1':      # s5: huge empty hall (far walls only), L 100-150 m
        L, W, H = rng.uniform(100, 150), rng.uniform(60, 100), rng.uniform(14, 24); EMPTY = True
    if os.environ.get('S5_V1') == '1':        # s5: original scenegen v1 size ranges (with columns/pallets)
        L, W, H = rng.uniform(30, 60), rng.uniform(20, 40), rng.uniform(8, 14)
    floor = B.material('floor', tex_concrete(rng), 0.9)
    wall = B.material('wall', tex_corrugated(rng), 0.7)
    roof = B.material('roof', tex_plain(rng, tuple(rng.integers(60, 140, 3).tolist()), 0.25), 0.8)
    steel = B.material('steel', tex_steel(rng), 0.5)
    beam = B.material('beam', tex_steel(rng), 0.5)
    paint = B.material('paint', tex_plain(rng, (210, 180, 40), 0.1), 0.6)
    door = B.material('door', tex_corrugated(rng), 0.7)
    window = B.material('window', tex_plain(rng, (200, 215, 225), 0.1), 0.3)
    box = B.material('box', tex_cardboard(rng), 0.9)
    pallet = B.material('pallet', tex_plain(rng, (150, 115, 70), 0.3), 0.9)
    tile = rng.uniform(2.0, 5.0)
    B.quad(floor, (0, 0, 0), (L, 0, 0), (0, W, 0), tile)
    B.quad(roof, (0, 0, H), (0, W, 0), (L, 0, 0), tile)
    for c, e in (((0, 0, 0), (L, 0, 0)), ((L, 0, 0), (0, W, 0)), ((L, W, 0), (-L, 0, 0)), ((0, W, 0), (0, -W, 0))):
        B.quad(wall, c, e, (0, 0, H), rng.uniform(2.5, 5.0))
    # floor markings: lanes and parking boxes
    for y in np.arange(rng.uniform(3, 6), W - 2, rng.uniform(6, 10)):
        B.quad(paint, (1.0, y, 0.01), (L - 2, 0, 0), (0, 0.12, 0), 1.0)
    # columns on a grid, roof trusses
    sx, sy = rng.uniform(8, 13), rng.uniform(8, 13)
    for x in (np.arange(sx, L - 1, sx) if not EMPTY else []):
        for y in np.arange(sy, W - 1, sy):
            s = rng.uniform(0.3, 0.5)
            B.box(steel, (x - s / 2, y - s / 2, 0), (x + s / 2, y + s / 2, H), 1.0)
        B.box(beam, (x - 0.15, 0, H - 1.0), (x + 0.15, W, H - 0.4), 1.0)
    # roller doors and high windows
    for _ in range(rng.integers(2, 6)):
        x = rng.uniform(3, L - 8); w = rng.uniform(3, 5); h = rng.uniform(3.5, 5)
        B.quad(door, (x, 0.02, 0), (w, 0, 0), (0, 0, h), 1.0)
    for x in np.arange(2, L - 3, rng.uniform(4, 8)):
        B.quad(window, (x, W - 0.02, H - 2.5), (2.5, 0, 0), (0, 0, 1.2), 1.0)
    # a few pallets / box stacks near the walls (mostly empty)
    for _ in range(0 if EMPTY else rng.integers(3, int(rng.choice([12, 30, 60])))):   # s5: clutter density varies
        x = rng.choice([rng.uniform(1, 4), rng.uniform(L - 4, L - 1), rng.uniform(1, L - 1)])
        y = rng.choice([rng.uniform(1, 3), rng.uniform(W - 3, W - 1)])
        B.box(pallet, (x, y, 0), (x + 1.2, y + 1.0, 0.15), 0.5)
        hgt = rng.uniform(0.5, 2.0)
        B.box(box, (x + 0.05, y + 0.05, 0.15), (x + 1.15, y + 0.95, 0.15 + hgt), 1.0)
    return B, dict(kind='warehouse', size=[L, W, H], empty=EMPTY)


def forest(rng):
    B = Builder()
    S = rng.uniform(40, 100)                                    # square patch, metres (s5: wider)
    grass = B.material('ground', tex_grass(rng), 0.95)
    barks = [B.material(f'bark{k}', tex_bark(rng), 0.9) for k in range(3)]
    leaves = [B.material(f'leaves{k}', tex_leaves(rng), 0.9) for k in range(3)]
    rock = B.material('rock', tex_rock(rng), 0.9)
    # gently rolling ground
    n = 41
    hgt = (fractal(rng, size=n, octaves=3, base=2) - 0.5) * rng.uniform(0.5, 2.0)
    B.heightfield(grass, 0, 0, S, S, hgt, rng.uniform(1.5, 3.0))

    def ground(x, y):
        i = int(np.clip(y / S * (n - 1), 0, n - 1)); j = int(np.clip(x / S * (n - 1), 0, n - 1)); return hgt[i, j]
    spacing = rng.uniform(2.5, 8.0)   # s5: density varies more
    pts = []
    for x in np.arange(spacing / 2, S, spacing):
        for y in np.arange(spacing / 2, S, spacing):
            px, py = x + rng.uniform(-0.4, 0.4) * spacing, y + rng.uniform(-0.4, 0.4) * spacing
            edge = min(px, py, S - px, S - py) < 6.0
            if edge or rng.random() < 0.8:
                pts.append((px, py, edge))
    for px, py, edge in pts:
        z0 = ground(px, py) - 0.2
        r = rng.uniform(0.12, 0.45); h = rng.uniform(8, 20); k = rng.integers(0, 3)
        B.cylinder(barks[k], (px, py, z0), r, h, seg=8, tile=1.0, top_radius=r * 0.6)
        if rng.random() < 0.85:                                # canopy blobs high up
            for _ in range(rng.integers(1, 4)):
                cz = z0 + rng.uniform(0.55, 0.9) * h
                rr = rng.uniform(1.5, 3.5)
                B.blob(leaves[k], (px + rng.uniform(-1, 1), py + rng.uniform(-1, 1), cz), (rr, rr, rr * rng.uniform(0.6, 1.2)), seg=10, rng=rng, tile=1.0)
        if edge:                                               # dense low foliage closes the boundary for the probes
            B.blob(leaves[k], (px, py, z0 + 1.5), (2.5, 2.5, 2.0), seg=10, rng=rng, tile=1.0)
    for _ in range(int(S * S / 40)):                           # bushes and rocks
        px, py = rng.uniform(2, S - 2, 2)
        if rng.random() < 0.6:
            B.blob(leaves[rng.integers(0, 3)], (px, py, ground(px, py) + 0.3), tuple(rng.uniform(0.4, 1.0, 3)), seg=8, rng=rng)
        else:
            B.blob(rock, (px, py, ground(px, py)), tuple(rng.uniform(0.2, 0.8, 3)), seg=8, rng=rng)
    return B, dict(kind='forest', size=[S, S], spacing=spacing, trees=len(pts))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--kind', required=True, choices=['warehouse', 'forest'])
    ap.add_argument('--count', type=int, default=1); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for k in range(a.count):
        rng = np.random.default_rng(a.seed * 1000 + k)
        B, info = (warehouse if a.kind == 'warehouse' else forest)(rng)
        bg = (0.0, 0.0, 0.0) if a.kind == 'warehouse' else (0.55, 0.70, 0.90)
        path = out / f'{a.kind}-{a.seed:03d}-{k:03d}.glb'
        B.write(path, background=bg)
        print(path, json.dumps(info), f'{path.stat().st_size / 1e6:.1f} MB')
