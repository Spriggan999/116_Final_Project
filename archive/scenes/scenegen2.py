"""Procedural warehouses and forests, version 2 (more realistic than scenegen.py).

Differences from v1:
  shapes    warehouse: I-beam columns with safety bands, roof trusses with web members, purlins, wall girts, block
            lower walls, high-bay lamps, sprinkler pipes, conduits, pallet racks and clutter along the walls, floor
            joints/markings; forest: bent tapered trunks with branches, clumped canopies, conifers, snags, fallen logs,
            stumps, rocks, ferns, grass tufts, rolling ground.
  textures  1024 px, normal maps from height, several variants per surface placed per patch with random offset and
            rotation (no visible repetition), stains/cracks/tire marks/moss.
  lighting  point lights that cast shadows (the renderer's directional lights cast none): warehouse high-bay lamps
            (+ emissive fixtures, skylights, open doors to daylight); forest sun = far point light, sky colour,
            sky-coloured ambient; overcast variant.

    python scenegen2.py OUT_DIR --kind warehouse|forest --count N --seed S
"""
import argparse, io, json, struct
from pathlib import Path
import numpy as np
import cv2
from PIL import Image

TEX = 1024


# ============================================================================================ textures
def fractal(rng, size=TEX, octaves=6, base=4, persistence=0.55):
    """Tileable fractal value noise in [0, 1]."""
    out = np.zeros((size, size), np.float32); amp = 1.0; total = 0.0
    for o in range(octaves):
        n = base * 2 ** o
        if n > size:
            break
        g = rng.random((n, n)).astype(np.float32)
        g = np.concatenate([g, g[:1]], 0); g = np.concatenate([g, g[:, :1]], 1)
        up = cv2.resize(g, (size + size // n, size + size // n), interpolation=cv2.INTER_CUBIC)[:size, :size]
        out += amp * up; total += amp; amp *= persistence
    out /= total
    return (out - out.min()) / (out.max() - out.min() + 1e-6)


def colorize(gray, c0, c1):
    c0, c1 = np.array(c0, np.float32), np.array(c1, np.float32)
    return gray[..., None] * (c1 - c0) + c0


def normal_map(h, strength=4.0):
    """Tangent-space normal map (uint8 RGB) from a height map in [0, 1] (wrap-around gradients)."""
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5 * strength
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5 * strength
    n = np.stack([-gx, gy, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return ((n * 0.5 + 0.5) * 255).astype(np.uint8)


def blotches(rng, img, count, rmin, rmax, color, alpha, size=TEX):
    for _ in range(count):
        cx, cy = rng.integers(0, size, 2); r = int(rng.integers(rmin, rmax))
        m = np.zeros((size, size), np.float32); cv2.circle(m, (int(cx), int(cy)), r, 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), max(1, r / 2.5)) * alpha * (0.5 + 0.5 * fractal(rng, size, 4, 8))
        img[:] = img * (1 - m[..., None]) + np.array(color, np.float32) * m[..., None]
    return img


def cracks(rng, img, count, color, size=TEX, h=None):
    for _ in range(count):
        p = rng.integers(0, size, 2).astype(float); ang = rng.uniform(0, 2 * np.pi)
        for _ in range(int(rng.integers(10, 60))):
            ang += rng.normal(0, 0.5); q = p + 8 * np.array([np.cos(ang), np.sin(ang)])
            cv2.line(img, tuple(int(v) % size for v in p), tuple(int(v) % size for v in q), color, 1)
            if h is not None:
                cv2.line(h, tuple(int(v) % size for v in p), tuple(int(v) % size for v in q), 0.0, 1)
            p = q
    return img


def tex_concrete_floor(rng):
    n = fractal(rng, octaves=7, base=2); fine = fractal(rng, octaves=3, base=128)
    img = colorize(0.7 * n + 0.3 * fine, (105, 104, 100), (165, 162, 155))
    blotches(rng, img, int(rng.integers(3, 9)), 30, 160, (80, 78, 72), 0.6)          # oil / water stains
    blotches(rng, img, int(rng.integers(2, 6)), 40, 200, (185, 182, 175), 0.4)       # scuffed / dusty patches
    for _ in range(int(rng.integers(2, 7))):                                          # tire marks: dark arcs
        c = rng.integers(-TEX // 2, TEX + TEX // 2, 2); r = int(rng.integers(TEX // 3, TEX * 2)); a0 = rng.uniform(0, 360)
        cv2.ellipse(img, (int(c[0]), int(c[1])), (r, r), 0, a0, a0 + rng.uniform(20, 70), (70, 70, 68), int(rng.integers(6, 14)))
    h = 0.6 * n + 0.4 * fine
    cracks(rng, img, int(rng.integers(1, 5)), (60, 60, 58), h=h)
    img = cv2.GaussianBlur(img, (0, 0), 0.7)
    img *= 135.0 / img.mean() * rng.uniform(0.97, 1.03)                                  # slabs differ only slightly
    return img, normal_map(h, 2.0)


def tex_block_wall(rng):
    """Concrete masonry units (390 x 190 mm + 10 mm joints): texture covers 2 m x 2 m."""
    base = rng.choice([(150, 148, 140), (175, 172, 165), (120, 125, 130), (190, 185, 170)])
    n = fractal(rng, octaves=7, base=8); fine = fractal(rng, octaves=2, base=256)
    img = colorize(0.6 * n + 0.4 * fine, tuple(0.8 * np.array(base)), tuple(1.1 * np.array(base)))
    h = 0.5 + 0.2 * fine
    px = TEX / 2.0                                                                    # px per metre
    for row in range(10):
        y0 = int(row * 0.2 * px); off = 0.2 * px if row % 2 else 0
        cv2.line(img, (0, y0), (TEX, y0), tuple(float(v) for v in 0.65 * np.array(base)), 4); cv2.line(h, (0, y0), (TEX, y0), 0.0, 4)
        for k in range(-1, 6):
            x = int(k * 0.4 * px + off)
            cv2.line(img, (x, y0), (x, y0 + int(0.2 * px)), tuple(float(v) for v in 0.65 * np.array(base)), 4); cv2.line(h, (x, y0), (x, y0 + int(0.2 * px)), 0.0, 4)
    blotches(rng, img, int(rng.integers(2, 6)), 20, 120, tuple(0.7 * np.array(base)), 0.5)
    return img, normal_map(cv2.GaussianBlur(h, (0, 0), 1.0), 6.0)


def tex_corrugated(rng):
    """Profiled metal cladding, ribs vertical: texture covers 2 m."""
    x = np.arange(TEX, dtype=np.float32); period = TEX / 2 / rng.choice([5.0, 6.0, 8.0])
    prof = np.clip(np.sin(2 * np.pi * x / period) * 1.6, -1, 1) * 0.5 + 0.5
    h = np.repeat(prof[None, :], TEX, 0)
    base = np.array(rng.choice([(150, 158, 165), (175, 172, 160), (120, 132, 150), (165, 145, 115), (200, 200, 195)]), np.float32)
    shade = 0.85 + 0.15 * h
    img = base * shade[..., None] * (0.9 + 0.1 * fractal(rng, octaves=5, base=4))[..., None]
    for y in range(int(rng.integers(0, 200)), TEX, int(rng.integers(300, 600))):       # panel laps + screws
        cv2.line(img, (0, y), (TEX, y), tuple(float(v) for v in 0.6 * base), 2)
        for xs in range(0, TEX, int(period * 2)):
            cv2.circle(img, (xs, y + 6), 2, tuple(float(v) for v in 0.5 * base), -1)
    blotches(rng, img, int(rng.integers(2, 8)), 20, 140, (110, 85, 60), 0.35)       # rust / dirt streaks
    dirt = cv2.resize(rng.random((4, 64)).astype(np.float32), (TEX, TEX), interpolation=cv2.INTER_CUBIC)
    img *= (0.85 + 0.15 * dirt)[..., None]
    return img, normal_map(h, 10.0)


def tex_paint_metal(rng, color):
    n = fractal(rng, octaves=6, base=8)
    img = colorize(n, tuple(0.85 * np.array(color)), tuple(1.08 * np.array(color)))
    blotches(rng, img, int(rng.integers(2, 6)), 5, 40, (90, 80, 70), 0.6)              # chipped paint
    return img, normal_map(n, 1.0)


def tex_safety(rng):
    """Yellow/black diagonal stripes (column guards, floor hatching)."""
    y, x = np.mgrid[0:TEX, 0:TEX]
    s = ((x + y) // (TEX // 8)) % 2
    img = np.where(s[..., None] == 0, np.array((215, 180, 30), np.float32), np.array((30, 30, 30), np.float32))
    img *= (0.85 + 0.15 * fractal(rng, octaves=5, base=8))[..., None]
    blotches(rng, img, 6, 10, 60, (120, 110, 90), 0.5)
    return img, None


def tex_cardboard(rng):
    n = fractal(rng, octaves=5, base=16)
    img = colorize(n, (125, 90, 55), (185, 145, 98))
    for y in range(0, TEX, TEX // 4):
        img[y + TEX // 8 - 16:y + TEX // 8 + 16] = (170, 150, 120)                     # tape
        cv2.putText(img, str(rng.choice(["FRAGILE", "THIS SIDE UP", "LOT 42", "B-17", "KEEP DRY", "A-03"])), (40, y + 200),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.4, (45, 35, 25), 5)
    return img, None


def tex_wrap(rng):
    """Shrink-wrapped pallet load."""
    n = fractal(rng, octaves=6, base=8); streak = cv2.resize(rng.random((64, 4)).astype(np.float32), (TEX, TEX), interpolation=cv2.INTER_CUBIC)
    g = 0.5 * n + 0.5 * streak
    img = colorize(g, (150, 155, 160), (225, 228, 230))
    return img, normal_map(g, 3.0)


def tex_wood(rng, c0=(110, 80, 50), c1=(175, 135, 90)):
    streak = cv2.resize(rng.random((8, 256)).astype(np.float32), (TEX, TEX), interpolation=cv2.INTER_CUBIC)
    g = 0.6 * streak + 0.4 * fractal(rng, octaves=5, base=16)
    return colorize(g, c0, c1), normal_map(g, 2.0)


def tex_signs(rng):
    img = np.full((TEX, TEX, 3), 235, np.float32)
    kinds = [("EXIT", (30, 140, 50), (255, 255, 255)), ("FIRE", (200, 30, 30), (255, 255, 255)), ("AISLE 7", (240, 200, 20), (20, 20, 20)),
             ("DOCK 3", (30, 70, 160), (255, 255, 255)), ("NO SMOKING", (255, 255, 255), (200, 20, 20)), ("SAFETY FIRST", (30, 120, 60), (255, 255, 255))]
    for k, (txt, bg, fg) in enumerate(kinds):
        r, c = divmod(k, 2); y0, x0 = r * TEX // 3, c * TEX // 2
        img[y0 + 8:y0 + TEX // 3 - 8, x0 + 8:x0 + TEX // 2 - 8] = bg
        cv2.putText(img, txt, (x0 + 30, y0 + TEX // 6 + 20), cv2.FONT_HERSHEY_SIMPLEX, 1.8 if len(txt) < 8 else 1.2, fg, 6)
    return img, None


def tex_grass_ground(rng, dry):
    n = fractal(rng, octaves=7, base=2); blades = fractal(rng, octaves=2, base=256)
    g = 0.55 * n + 0.45 * blades
    green = ((70, 75, 35), (150, 150, 75)) if dry else ((35, 60, 22), (105, 140, 55))
    img = colorize(g, *green)
    soil = fractal(rng, octaves=5, base=8) > rng.uniform(0.55, 0.7)
    img[soil] = colorize(fractal(rng, octaves=5, base=32), (60, 45, 30), (125, 100, 70))[soil]
    leaves = rng.random((TEX, TEX)) > 0.992                                              # leaf litter
    lc = colorize(rng.random((TEX, TEX)).astype(np.float32), (110, 70, 30), (190, 150, 70))
    msk = cv2.dilate(leaves.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 5))) > 0
    img[msk] = lc[msk]
    twigs = np.zeros((TEX, TEX), np.uint8)
    for _ in range(150):
        p = rng.integers(0, TEX, 2); q = p + rng.integers(-30, 31, 2)
        cv2.line(twigs, tuple(int(v) for v in p), tuple(int(v) for v in q), 1, 2)
    img[twigs > 0] = (70, 50, 30)
    h = 0.6 * n + 0.4 * blades + 0.3 * msk
    return img, normal_map(h, 3.0)


def tex_bark(rng, kind):
    if kind == 'birch':
        n = fractal(rng, octaves=6, base=4)
        img = colorize(n, (190, 188, 180), (235, 232, 225))
        for _ in range(60):                                                                 # dark lenticels
            x, y = rng.integers(0, TEX, 2); w = int(rng.integers(20, 120))
            cv2.ellipse(img, (int(x), int(y)), (w, int(rng.integers(3, 8))), 0, 0, 360, (40, 38, 35), -1)
        h = n
    else:
        streak = cv2.resize(rng.random((12, 512)).astype(np.float32), (TEX, TEX), interpolation=cv2.INTER_CUBIC)
        fis = np.abs(np.sin(np.linspace(0, rng.uniform(20, 40) * np.pi, TEX)))[None, :] ** 0.4
        g = np.clip(0.45 * streak + 0.35 * fractal(rng, octaves=7, base=4) + 0.3 * fis, 0, 1)
        c = ((40, 30, 22), (120, 95, 70)) if kind == 'oak' else ((55, 35, 25), (140, 85, 55))
        img = colorize(g, *c); h = g
    if kind == 'oak':                                                                       # soft moss on one side
        mw = np.clip((fractal(rng, octaves=6, base=4) - 0.55) * 4, 0, 0.6)[..., None]
        img = img * (1 - mw) + np.array((60, 90, 35), np.float32) * mw
    return img, normal_map(h, 8.0)


def tex_leaves(rng, hue):
    """Foliage seen from a distance: leaf clusters with dark gaps."""
    n = fractal(rng, octaves=7, base=8); spots = fractal(rng, octaves=2, base=256)
    g = np.clip(0.5 * n + 0.6 * spots - 0.1, 0, 1)
    pal = {'green': ((18, 40, 12), (100, 150, 50)), 'dark': ((12, 30, 14), (60, 105, 45)), 'yellow': ((40, 50, 15), (160, 165, 60)),
           'autumn': ((60, 30, 10), (200, 120, 40)), 'conifer': ((16, 40, 24), (75, 120, 65))}[hue]
    img = colorize(g, *pal)
    return img, normal_map(g, 6.0)


def tex_rock(rng):
    n = fractal(rng, octaves=8, base=4)
    img = colorize(n, (75, 75, 72), (170, 165, 155))
    moss = fractal(rng, octaves=5, base=4) > 0.55
    img[moss] = img[moss] * 0.4 + np.array((65, 95, 40)) * 0.6
    lich = rng.random((TEX, TEX)) > 0.995
    img[cv2.dilate(lich.astype(np.uint8), np.ones((5, 5))) > 0] = (190, 185, 150)
    return img, normal_map(n, 6.0)


def tex_plain(rng, color, amp=0.12):
    n = fractal(rng, octaves=5, base=8)
    return colorize(n, tuple((1 - amp) * np.array(color)), tuple((1 + amp) * np.array(color))), None


# ============================================================================================ geometry
def frame(d):
    """Orthonormal (u, v) perpendicular to unit vector d."""
    a = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(d, a); u /= np.linalg.norm(u); return u, np.cross(d, u)


def grid_idx(R, C, closed=False):
    i, j = np.meshgrid(np.arange(R - 1), np.arange(C - 1), indexing='ij')
    a = i * C + j; b = a + 1; c = a + C + 1; e = a + C
    return np.stack([a, b, c, a, c, e], -1).reshape(-1)


class Builder:
    """Triangles per material (Z-up, metres) + lights + environment; write() converts to glTF Y-up."""
    def __init__(self, rng):
        self.rng = rng
        self.materials = []      # dict(name, img, normal, rough, metal, emissive)
        self.geo = {}
        self.lights = []         # (pos xyz, colour rgb, intensity)
        self.env = dict(background=(0, 0, 0), ambient=(0.3, 0.3, 0.3))

    def material(self, name, tex, roughness=0.8, metallic=0.0, emissive=None):
        img, nrm = tex
        self.materials.append(dict(name=name, img=np.clip(img, 0, 255).astype(np.uint8), normal=nrm, rough=roughness, metal=metallic, emissive=emissive))
        return len(self.materials) - 1

    def variants(self, name, maker, k, **kw):
        return [self.material(f'{name}{i}', maker(), **kw) for i in range(k)]

    def add(self, m, pos, nrm, uv, idx):
        if isinstance(m, (list, tuple)):
            m = m[int(self.rng.integers(0, len(m)))]
        g = self.geo.setdefault(m, dict(p=[], n=[], t=[], i=[], count=0))
        pos = np.asarray(pos, np.float32).reshape(-1, 3)
        g['i'].append(np.asarray(idx, np.int64).reshape(-1) + g['count'])
        g['p'].append(pos); g['n'].append(np.asarray(nrm, np.float32).reshape(-1, 3)); g['t'].append(np.asarray(uv, np.float32).reshape(-1, 2))
        g['count'] += len(pos)

    def light(self, pos, color, intensity):
        self.lights.append((tuple(float(v) for v in pos), tuple(float(c) for c in color), float(intensity)))

    # ---- primitives (UV in metres / tile, random offset so neighbours do not line up)
    def quad(self, m, corner, ea, eb, tile=1.0, rot=False):
        corner, ea, eb = (np.asarray(v, float) for v in (corner, ea, eb))
        p = np.array([corner, corner + ea, corner + ea + eb, corner + eb])
        n = np.cross(ea, eb); n /= np.linalg.norm(n) + 1e-12
        la, lb = np.linalg.norm(ea) / tile, np.linalg.norm(eb) / tile
        o = self.rng.random(2)
        uv = np.array([[0, 0], [la, 0], [la, lb], [0, lb]]) + o
        if rot and self.rng.random() < 0.5:
            uv = uv[:, ::-1]
        self.add(m, p, np.repeat(n[None], 4, 0), uv, [0, 1, 2, 0, 2, 3])

    def patches(self, mats, corner, ea, eb, size, tile):
        """Split a big quad into ~size patches, each with a random variant material and UV offset/rotation."""
        corner, ea, eb = (np.asarray(v, float) for v in (corner, ea, eb))
        na, nb = max(1, int(round(np.linalg.norm(ea) / size))), max(1, int(round(np.linalg.norm(eb) / size)))
        for i in range(na):
            for j in range(nb):
                self.quad(mats, corner + ea * i / na + eb * j / nb, ea / na, eb / nb, tile, rot=True)

    def box(self, m, lo, hi, tile=1.0):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float); d = hi - lo
        X, Y, Z = np.array([d[0], 0, 0]), np.array([0, d[1], 0]), np.array([0, 0, d[2]])
        if isinstance(m, (list, tuple)):
            m = m[int(self.rng.integers(0, len(m)))]
        self.quad(m, lo, Y, X, tile); self.quad(m, lo + Z, X, Y, tile)
        self.quad(m, lo, X, Z, tile); self.quad(m, lo + Y, Z, X, tile)
        self.quad(m, lo, Z, Y, tile); self.quad(m, lo + X, Y, Z, tile)

    def beam(self, m, p0, p1, w, h, tile=1.0):
        """Box of cross-section w x h along the segment p0 -> p1."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float); d = p1 - p0; L = np.linalg.norm(d); d /= L
        up = np.array([0, 0, 1.0]) if abs(d[2]) < 0.95 else np.array([1.0, 0, 0])
        u = np.cross(d, up); u /= np.linalg.norm(u); v = np.cross(u, d)
        c = p0 - u * w / 2 - v * h / 2
        self.quad(m, c, d * L, u * w, tile); self.quad(m, c + v * h, u * w, d * L, tile)
        self.quad(m, c, v * h, d * L, tile); self.quad(m, c + u * w, d * L, v * h, tile)

    def ibeam(self, m, base, h, size, flange, axis='x'):
        """Vertical I-section column: two flanges + web."""
        x, y, z = base; s = size / 2; t = flange
        if axis == 'x':
            self.box(m, (x - s, y - s, z), (x + s, y - s + t, z + h)); self.box(m, (x - s, y + s - t, z), (x + s, y + s, z + h))
            self.box(m, (x - t / 2, y - s, z), (x + t / 2, y + s, z + h))
        else:
            self.box(m, (x - s, y - s, z), (x - s + t, y + s, z + h)); self.box(m, (x + s - t, y - s, z), (x + s, y + s, z + h))
            self.box(m, (x - s, y - t / 2, z), (x + s, y + t / 2, z + h))

    def tube(self, m, pts, radii, seg=8, tile=1.0, caps=False):
        """Generalised cylinder along a polyline (trunks, branches, pipes); parallel-transported frames."""
        pts = np.asarray(pts, float); radii = np.broadcast_to(np.asarray(radii, float), (len(pts),))
        d = np.gradient(pts, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True)
        u, _ = frame(d[0]); U = []
        for k in range(len(pts)):
            u = u - np.dot(u, d[k]) * d[k]; u /= np.linalg.norm(u); U.append(u)
        U = np.array(U); V = np.cross(d, U)
        a = np.linspace(0, 2 * np.pi, seg + 1)
        ring = np.cos(a)[None, :, None] * U[:, None] + np.sin(a)[None, :, None] * V[:, None]          # (K, seg+1, 3)
        pos = pts[:, None] + ring * radii[:, None, None]
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        uv = np.stack(np.broadcast_arrays((a / (2 * np.pi) * 2 * np.pi * radii.mean() / tile)[None, :], (s / tile)[:, None]), -1)
        uv = uv + self.rng.random(2)
        self.add(m, pos, ring, uv, grid_idx(len(pts), seg + 1))
        if caps:
            for k, sgn in ((0, -1), (len(pts) - 1, 1)):
                c = pts[k]; rp = pos[k, :-1]
                self.add(m, np.vstack([c[None], rp]), np.repeat(sgn * d[k][None], seg + 1, 0), np.zeros((seg + 1, 2)),
                         np.stack([np.zeros(seg, int), 1 + np.arange(seg), 1 + (np.arange(seg) + 1) % seg], 1))

    def blob(self, m, center, radii, seg=8, rough=0.18, tile=1.0, flat_bottom=False):
        """Lumpy ellipsoid (foliage clump, bush, rock); smooth multi-frequency displacement."""
        rng = self.rng
        th = np.linspace(0, np.pi, seg // 2 + 1); ph = np.linspace(0, 2 * np.pi, seg + 1)
        T, P = np.meshgrid(th, ph, indexing='ij')
        d = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1)
        bump = np.ones(T.shape)
        for f in (2, 3, 5):
            w = rng.normal(0, 1, 3); w /= np.linalg.norm(w)
            bump += rough / f * 2 * np.sin(f * (d @ w) * 2 + rng.uniform(0, 6.28))
        bump += rough * 0.5 * (rng.random(T.shape) - 0.5)
        bump[:, -1] = bump[:, 0]; bump[0, :] = bump[0, 0]; bump[-1, :] = bump[-1, 0]
        q = d * np.asarray(radii) * bump[..., None]
        if flat_bottom:
            q[..., 2] = np.maximum(q[..., 2], -0.15 * radii[2])
        pos = np.asarray(center) + q
        uv = np.stack([P * radii[0] / tile, T * radii[2] / tile], -1) + rng.random(2)
        self.add(m, pos.reshape(-1, 3), d.reshape(-1, 3), uv.reshape(-1, 2), grid_idx(*T.shape))

    def cone(self, m, base, r, h, seg=12, jag=0.25, tile=1.0, droop=0.0):
        """Conifer whorl: jagged-rim cone (open), drooping rim."""
        a = np.linspace(0, 2 * np.pi, seg + 1)
        rr = r * (1 + jag * (self.rng.random(seg + 1) - 0.5) * 2); rr[-1] = rr[0]
        rim = np.stack([base[0] + rr * np.cos(a), base[1] + rr * np.sin(a), base[2] - droop * rr], 1)
        apex = np.array([base[0], base[1], base[2] + h])
        pos = np.vstack([rim, apex[None]])
        nrm = np.vstack([np.stack([np.cos(a), np.sin(a), np.full_like(a, r / h)], 1), [[0, 0, 1]]])
        uv = np.vstack([np.stack([a * r / tile, np.zeros_like(a)], 1), [[0, h / tile]]]) + self.rng.random(2)
        k = np.arange(seg)
        self.add(m, pos, nrm, uv, np.stack([k, k + 1, np.full(seg, seg + 1)], 1))
        under = np.array([base[0], base[1], base[2] + 0.35 * h])                            # underside: a flatter cone (branch layer)
        self.add(m, np.vstack([rim, under[None]]), np.vstack([-nrm[:-1], [[0, 0, -1]]]), uv,
                 np.stack([k + 1, k, np.full(seg, seg + 1)], 1))

    def blades(self, m, base_pts, heights, widths, lean, tile=0.5):
        """Grass blades / fern fronds: one triangle each, vectorised. lean = (N, 3) tip offset."""
        n = len(base_pts); ang = self.rng.uniform(0, np.pi, n)
        side = np.stack([np.cos(ang), np.sin(ang), np.zeros(n)], 1) * (widths / 2)[:, None]
        tip = base_pts + np.stack([np.zeros(n), np.zeros(n), heights], 1) + lean
        pos = np.stack([base_pts - side, base_pts + side, tip], 1)
        nrm = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0]); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
        uv = np.stack([np.zeros((n, 2)), np.stack([widths / tile, np.zeros(n)], 1), np.stack([widths / 2 / tile, heights / tile], 1)], 1)
        uv = uv + self.rng.random((n, 1, 2))
        self.add(m, pos.reshape(-1, 3), np.repeat(nrm, 3, 0), uv.reshape(-1, 2), np.arange(3 * n))

    def heightfield(self, m, x0, y0, sx, sy, h, tile=1.0):
        ny, nx = h.shape
        X, Y = np.meshgrid(np.linspace(x0, x0 + sx, nx), np.linspace(y0, y0 + sy, ny))
        gy, gx = np.gradient(h, sy / (ny - 1), sx / (nx - 1))
        nrm = np.stack([-gx, -gy, np.ones_like(h)], -1); nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
        self.add(m, np.stack([X, Y, h], -1), nrm, np.stack([X / tile, Y / tile], -1), grid_idx(ny, nx))

    # ---- GLB
    def write(self, path):
        blob = bytearray(); views, accessors, meshes, nodes, images, textures, materials = [], [], [], [], [], [], []

        def view(data, target=None):
            while len(blob) % 4:
                blob.append(0)
            v = dict(buffer=0, byteOffset=len(blob), byteLength=len(data))
            if target:
                v['target'] = target
            blob.extend(data); views.append(v); return len(views) - 1

        def image(arr):
            buf = io.BytesIO(); Image.fromarray(arr).save(buf, format='PNG', optimize=False, compress_level=6)
            images.append(dict(bufferView=view(buf.getvalue()), mimeType='image/png'))
            textures.append(dict(sampler=0, source=len(images) - 1)); return len(textures) - 1

        used_ext = set()
        for mt in self.materials:
            mat = dict(name=mt['name'], doubleSided=True,
                       pbrMetallicRoughness=dict(baseColorTexture=dict(index=image(mt['img'])), metallicFactor=mt['metal'], roughnessFactor=mt['rough']))
            if mt['normal'] is not None:
                mat['normalTexture'] = dict(index=image(mt['normal']))
            if mt['emissive'] is not None:
                col, strength = mt['emissive']
                mat['emissiveFactor'] = list(col)
                mat['extensions'] = dict(KHR_materials_emissive_strength=dict(emissiveStrength=strength)); used_ext.add('KHR_materials_emissive_strength')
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
        gltf = dict(asset=dict(version='2.0', generator='scenegen2'), scene=0,
                    scenes=[dict(name='scene', nodes=list(range(len(nodes))),
                                 extras=dict(rl_tools=dict(environment=dict(ambient=list(self.env['ambient']), background=list(self.env['background']), mode='solid'))))],
                    nodes=nodes, meshes=meshes, accessors=accessors, bufferViews=views,
                    buffers=[dict(byteLength=len(blob))], images=images, textures=textures, materials=materials,
                    samplers=[dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)])
        if ext:
            gltf['extensions'] = ext
        if used_ext:
            gltf['extensionsUsed'] = sorted(used_ext)
        js = json.dumps(gltf, separators=(',', ':')).encode(); js += b' ' * ((4 - len(js) % 4) % 4)
        while len(blob) % 4:
            blob.append(0)
        with open(path, 'wb') as f:
            f.write(struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(js) + 8 + len(blob)))
            f.write(struct.pack('<I4s', len(js), b'JSON')); f.write(js)
            f.write(struct.pack('<I4s', len(blob), b'BIN\x00')); f.write(bytes(blob))
        return sum(len(np.concatenate(g['i'])) // 3 for g in self.geo.values())


# ============================================================================================ warehouse
def warehouse(rng):
    B = Builder(rng)
    L, W, H = rng.uniform(30, 60), rng.uniform(20, 40), rng.uniform(8, 14)
    floor = B.variants('floor', lambda: tex_concrete_floor(rng), 3, roughness=0.55)
    block = B.material('block', tex_block_wall(rng), 0.9)
    clad = B.variants('clad', lambda: tex_corrugated(rng), 2, roughness=0.45, metallic=0.3)
    roofdeck = B.material('roofdeck', tex_corrugated(rng), 0.6, 0.2)
    colc = tuple(rng.choice([(70, 72, 80), (185, 105, 40), (60, 90, 140), (200, 170, 40), (120, 125, 130)]).tolist())
    steel = B.material('steel', tex_paint_metal(rng, colc), 0.5, 0.2)
    truss = B.material('truss', tex_paint_metal(rng, tuple(rng.choice([(200, 200, 195), (90, 95, 100), (150, 155, 160)]).tolist())), 0.5, 0.2)
    galv = B.material('galv', tex_paint_metal(rng, (170, 172, 175)), 0.35, 0.8)
    safety = B.material('safety', tex_safety(rng), 0.6)
    yellow = B.material('yellow', tex_plain(rng, (215, 185, 35), 0.08), 0.6)
    white = B.material('white', tex_plain(rng, (225, 225, 220), 0.06), 0.6)
    rack_up = B.material('rackup', tex_paint_metal(rng, (40, 70, 150)), 0.5, 0.2)
    rack_bm = B.material('rackbm', tex_paint_metal(rng, (215, 110, 30)), 0.5, 0.2)
    pallet = B.material('pallet', tex_wood(rng), 0.9)
    boxes = B.variants('box', lambda: tex_cardboard(rng), 2, roughness=0.9)
    wrap = B.material('wrap', tex_wrap(rng), 0.3)
    signs = B.material('signs', tex_signs(rng), 0.7)
    sprink = B.material('sprinkler', tex_paint_metal(rng, (190, 40, 30)), 0.5, 0.3)
    door = B.material('door', tex_corrugated(rng), 0.5, 0.4)
    outside = B.material('outside', tex_plain(rng, (200, 205, 210), 0.05), 1.0, emissive=((1.0, 0.98, 0.95), 1.6))
    sky_light = B.material('skylight', tex_plain(rng, (230, 235, 240), 0.03), 1.0, emissive=((0.95, 0.97, 1.0), 1.4))
    lamp_glow = B.material('lampglow', tex_plain(rng, (255, 250, 235), 0.0), 1.0, emissive=((1.0, 0.96, 0.88), 3.0))

    # floor (4 m patches of 3 variants), saw-cut joints, markings
    joint = rng.uniform(5, 7)
    xs = np.append(np.arange(0, L, joint), L); ys = np.append(np.arange(0, W, joint), W)
    for x0, x1 in zip(xs[:-1], xs[1:]):
        for y0, y1 in zip(ys[:-1], ys[1:]):
            B.quad(floor, (x0, y0, 0), (x1 - x0, 0, 0), (0, y1 - y0, 0), 4.0, rot=True)
    for x in np.arange(joint, L, joint):
        B.quad(block, (x - 0.004, 0, 0.002), (0.008, 0, 0), (0, W, 0), 2.0)
    for y in np.arange(joint, W, joint):
        B.quad(block, (0, y - 0.004, 0.002), (L, 0, 0), (0, 0.008, 0), 2.0)
    lane = rng.uniform(4, 7)
    for y in (lane, W - lane):
        B.quad(yellow, (2.0, y, 0.004), (L - 4, 0, 0), (0, 0.10, 0), 1.0)
    for _ in range(int(rng.integers(2, 5))):                                             # hatched zones
        x, y = rng.uniform(3, L - 6), rng.choice([rng.uniform(1, 3), rng.uniform(W - 5, W - 3)])
        B.quad(safety, (x, y, 0.004), (rng.uniform(1.5, 3), 0, 0), (0, rng.uniform(1.5, 2.5), 0), 1.0)

    # walls: block to hb, cladding above, girts, wall columns
    hb = rng.uniform(1.5, 2.6)
    for c, e in (((0, 0, 0), (L, 0, 0)), ((L, 0, 0), (0, W, 0)), ((L, W, 0), (-L, 0, 0)), ((0, W, 0), (0, -W, 0))):
        c, e = np.array(c, float), np.array(e, float)
        B.patches([block], c, e, (0, 0, hb), 2.0, 2.0)
        B.patches(clad, c + (0, 0, hb), e, (0, 0, H - hb), 6.0, 2.0)
        nrm = np.cross((0, 0, 1.0), e / np.linalg.norm(e))
        for z in np.arange(hb + 1.8, H - 0.5, rng.uniform(1.8, 2.4)):
            B.beam(steel, c + nrm * 0.08 + (0, 0, z), c + e + nrm * 0.08 + (0, 0, z), 0.12, 0.2)
    bay = rng.uniform(6, 9)
    for x in np.arange(bay, L - 1, bay):
        for y in (0.25, W - 0.25):
            B.ibeam(steel, (x, y, 0), H, 0.4, 0.03, 'x')

    # interior columns with safety guards, roof trusses, purlins, skylights
    sy = rng.uniform(10, 14); ys = np.arange(sy, W - 2, sy)
    for x in np.arange(bay, L - 1, bay):
        for y in ys:
            B.ibeam(steel, (x, y, 0), H, rng.uniform(0.35, 0.5), 0.03, rng.choice(['x', 'y']))
            B.box(safety, (x - 0.32, y - 0.32, 0), (x + 0.32, y + 0.32, 1.2))
        zb, zt = H - 1.6, H - 0.15                                                       # bottom/top chord
        B.beam(truss, (x, 0, zb), (x, W, zb), 0.12, 0.12); B.beam(truss, (x, 0, zt), (x, W, zt), 0.14, 0.14)
        n = int(W / 1.6)
        for k in range(n):
            y0, y1 = k * W / n, (k + 1) * W / n
            B.beam(truss, (x, y0, zb), (x, y1, zt), 0.06, 0.06) if k % 2 == 0 else B.beam(truss, (x, y0, zt), (x, y1, zb), 0.06, 0.06)
            if k > 0:
                B.beam(truss, (x, y0, zb), (x, y0, zt), 0.05, 0.05)
    for y in np.arange(1.5, W, rng.uniform(1.5, 2.2)):
        B.beam(galv, (0, y, H - 0.08), (L, y, H - 0.08), 0.06, 0.15)
    B.patches([roofdeck], (0, 0, H), (0, W, 0), (L, 0, 0), 8.0, 2.0)
    for x in np.arange(bay / 2, L - 2, bay * 2):
        if rng.random() < 0.6:
            B.quad(sky_light, (x - 1.0, W / 2 - 3, H - 0.02), (2.0, 0, 0), (0, 6, 0), 2.0)

    # sprinkler mains and branch lines, conduit along a wall
    for y in np.arange(3, W, rng.uniform(3.5, 5)):
        B.tube(sprink, [(0.5, y, H - 0.8), (L - 0.5, y, H - 0.8)], 0.035, seg=6)
    for z in (rng.uniform(2.8, 3.5),):
        B.tube(galv, [(0.06, 0.5, z), (0.06, W - 0.5, z)], 0.025, seg=6)

    # high-bay lamps: emissive fixture + shadow-casting point light (at most 24 lights; the rest only glow)
    lx, ly = rng.uniform(7, 10), rng.uniform(7, 10)
    lamps = [(x, y) for x in np.arange(lx / 2, L, lx) for y in np.arange(ly / 2, W, ly)]
    zl = H - rng.uniform(1.8, 2.5)
    inten = rng.uniform(30, 55) * (zl / 8.0) ** 2
    warm = np.array(rng.choice([(1.0, 0.92, 0.80), (1.0, 0.98, 0.95), (0.95, 0.97, 1.0)]))
    on = rng.permutation(len(lamps))[:24]
    for k, (x, y) in enumerate(lamps):
        B.cone(galv, (x, y, zl), 0.28, 0.35, seg=12, jag=0.0)
        B.tube(galv, [(x, y, zl + 0.3), (x, y, H - 0.1)], 0.01, seg=4)
        B.quad(lamp_glow, (x - 0.2, y - 0.2, zl - 0.001), (0, 0.4, 0), (0.4, 0, 0), 1.0)
        if k in on:
            B.light((x, y, zl - 0.15), warm, inten * len(lamps) / len(on))

    # roller doors (some open to bright outside), personnel doors, high windows
    for _ in range(int(rng.integers(2, 6))):
        x = rng.uniform(3, L - 8); w = rng.uniform(3.5, 5); h = rng.uniform(4, 5.5)
        opened = rng.random() < 0.35
        frac = rng.uniform(0.6, 1.0) if opened else 0.0
        if frac > 0:
            B.quad(outside, (x, 0.03, 0), (w, 0, 0), (0, 0, h * frac), 1.0)
        B.quad(door, (x, 0.03, h * frac), (w, 0, 0), (0, 0, h * (1 - frac) + 0.001), 1.0)
        B.box(safety, (x - 0.15, 0.03, 0), (x, 0.3, 1.2)); B.box(safety, (x + w, 0.03, 0), (x + w + 0.15, 0.3, 1.2))
    for x in np.arange(2, L - 3, rng.uniform(4, 8)):
        B.quad(outside, (x, W - 0.03, H - 2.8), (2.4, 0, 0), (0, 0, 1.1), 1.0)
    # wall signs and fire points
    for _ in range(int(rng.integers(4, 9))):
        wall = rng.integers(0, 4); s = rng.uniform(0.6, 1.2)
        if wall < 2:
            x = rng.uniform(1, L - 2); y = 0.04 if wall == 0 else W - 0.04
            B.quad(signs, (x, y, rng.uniform(2.0, 3.5)), (s, 0, 0), (0, 0, s * 0.6), 2.0)
        else:
            y = rng.uniform(1, W - 2); x = 0.04 if wall == 2 else L - 0.04
            B.quad(signs, (x, y, rng.uniform(2.0, 3.5)), (0, s, 0), (0, 0, s * 0.6), 2.0)

    # pallet racks along 1-2 long walls (centre stays empty), pallets / wrapped loads / boxes near walls
    for y0, sgn in [(0.6, 1), (W - 0.6, -1)][:int(rng.integers(1, 3))]:
        depth = 1.1; xa = rng.uniform(2, 6); xb = L - rng.uniform(2, 6); levels = np.arange(0, min(H - 3, 7.5), rng.uniform(1.6, 2.0))
        for x in np.arange(xa, xb + 0.01, 2.7):
            for dy in (0, depth):
                B.box(rack_up, (x - 0.05, y0 + sgn * dy - 0.04, 0), (x + 0.05, y0 + sgn * dy + 0.04, levels[-1] + 1.4))
        for z in levels[1:]:
            for dy in (0, depth):
                B.beam(rack_bm, (xa, y0 + sgn * dy, z), (xb, y0 + sgn * dy, z), 0.05, 0.12)
        for x in np.arange(xa, xb - 2.6, 2.7):
            for z in levels:
                for k in range(2):
                    if rng.random() < 0.7:
                        x0 = x + 0.15 + k * 1.25; y1 = y0 + sgn * 0.05; y2 = y0 + sgn * (depth - 0.05)
                        lo = (x0, min(y1, y2), z + 0.06); hi = (x0 + 1.15, max(y1, y2), z + 0.2)
                        B.box(pallet, lo, hi, 0.5)
                        hh = rng.uniform(0.6, 1.3)
                        B.box(wrap if rng.random() < 0.5 else boxes, (lo[0] + 0.05, lo[1] + 0.05, hi[2]), (hi[0] - 0.05, hi[1] - 0.05, hi[2] + hh), 1.0)
    for _ in range(int(rng.integers(4, 14))):
        x = rng.uniform(1, L - 2); y = rng.choice([rng.uniform(2.2, 3.5), rng.uniform(W - 4.5, W - 3.2)])
        B.box(pallet, (x, y, 0), (x + 1.2, y + 1.0, 0.15), 0.5)
        for s in range(int(rng.integers(1, 4))):
            z = 0.15 + s * 0.45; sh = rng.uniform(-0.05, 0.05)
            B.box(boxes, (x + 0.05 + sh, y + 0.05, z), (x + 1.15 + sh, y + 0.95, z + 0.44), 1.0)
    for _ in range(int(rng.integers(3, 8))):                                              # bollards
        x = rng.uniform(2, L - 2); y = rng.choice([lane - 0.5, W - lane + 0.5])
        B.tube(yellow, [(x, y, 0), (x, y, 1.1)], 0.08, seg=10, caps=True)

    B.env = dict(background=(0.85, 0.87, 0.9), ambient=tuple((rng.uniform(0.12, 0.22) * np.array([1.0, 1.0, 1.0])).tolist()))
    return B, dict(kind='warehouse', size=[L, W, H], lamps=len(lamps), lights=len(B.lights))


# ============================================================================================ forest
def forest(rng):
    B = Builder(rng)
    S = rng.uniform(50, 80)
    dry = rng.random() < 0.3
    ground = B.variants('ground', lambda: tex_grass_ground(rng, dry), 3, roughness=0.95)
    barks = {k: B.material(f'bark_{k}', tex_bark(rng, k), 0.95) for k in ('oak', 'pine', 'birch')}
    season = rng.choice(['green', 'green', 'dark', 'yellow', 'autumn'])
    leaves = B.variants('leaves', lambda: tex_leaves(rng, season), 2, roughness=0.8) + [B.material('leaves_d', tex_leaves(rng, 'dark'), 0.8)]
    needles = B.variants('needles', lambda: tex_leaves(rng, 'conifer'), 2, roughness=0.85)
    grass_blade = B.material('blade', tex_leaves(rng, 'yellow' if dry else 'green'), 0.9)
    fern = B.material('fern', tex_leaves(rng, 'green'), 0.85)
    rock = B.variants('rock', lambda: tex_rock(rng), 2, roughness=0.9)
    deadwood = B.material('deadwood', tex_wood(rng, (80, 70, 60), (150, 140, 125)), 0.95)

    n = 81
    hgt = (fractal(rng, size=n, octaves=4, base=2) - 0.5) * rng.uniform(0.6, 2.5)
    step = (n - 1) // 8                                             # 8 x 8 ground patches, each a random variant
    for i in range(0, n - 1, step):
        for j in range(0, n - 1, step):
            sub = hgt[i:i + step + 1, j:j + step + 1]
            B.heightfield(ground, j / (n - 1) * S, i / (n - 1) * S, step / (n - 1) * S, step / (n - 1) * S, sub, rng.uniform(2.5, 4.0))

    def gz(x, y):
        """Ground height (bilinear in the heightfield)."""
        gx_ = np.clip(np.asarray(x, np.float64) / S * (n - 1), 0.0, n - 1 - 1e-6)
        gy_ = np.clip(np.asarray(y, np.float64) / S * (n - 1), 0.0, n - 1 - 1e-6)
        c0 = gx_.astype(np.int64); r0 = gy_.astype(np.int64)
        c1 = np.minimum(c0 + 1, n - 1); r1 = np.minimum(r0 + 1, n - 1)
        wa = gx_ - c0; wb = gy_ - r0
        return hgt[r0, c0] * (1 - wa) * (1 - wb) + hgt[r0, c1] * wa * (1 - wb) + hgt[r1, c0] * (1 - wa) * wb + hgt[r1, c1] * wa * wb

    spacing = rng.uniform(3.0, 6.0); conifer_frac = rng.uniform(0.0, 0.7); birch_frac = rng.uniform(0, 0.25)
    pts = []
    for x in np.arange(spacing / 2, S, spacing):
        for y in np.arange(spacing / 2, S, spacing):
            px, py = x + rng.uniform(-0.45, 0.45) * spacing, y + rng.uniform(-0.45, 0.45) * spacing
            edge = min(px, py, S - px, S - py) < 6.0
            if edge or rng.random() < 0.8:
                pts.append((px, py, edge))

    def broadleaf(px, py, z0, edge, bark):
        h = rng.uniform(9, 20); r = rng.uniform(0.15, 0.45) * (0.7 if bark == barks['birch'] else 1.0)
        lean = rng.normal(0, 0.04, 2); K = 7
        t = np.linspace(0, 1, K)
        bend = np.stack([lean[0] * t * h + 0.15 * np.sin(t * 3 + rng.uniform(0, 6)), lean[1] * t * h + 0.15 * np.cos(t * 3 + rng.uniform(0, 6)), t * h], 1)
        trunk = np.array([px, py, z0 - 0.3]) + bend
        radii = r * (1 - 0.65 * t) * (1 + 0.35 * np.exp(-t * 12))                       # root flare
        B.tube(bark, trunk, radii, seg=12, tile=1.0)
        crown0 = rng.uniform(0.35, 0.55)
        nb = int(rng.integers(5, 10))
        for b in range(nb):
            f = crown0 + (0.95 - crown0) * (b + rng.random()) / nb
            base = trunk[0] + (trunk[-1] - trunk[0]) * f
            if base[2] - z0 < 3.2:
                continue
            az = rng.uniform(0, 2 * np.pi); el = rng.uniform(0.4, 1.0); ln = rng.uniform(1.5, 4.5) * (1.2 - f)
            dvec = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
            mid = base + dvec * ln * 0.5 + rng.normal(0, 0.15, 3); tip = base + dvec * ln + np.array([0, 0, -0.2 * ln * rng.random()])
            rb = r * (1 - f) * 0.5 + 0.02
            B.tube(bark, [base, mid, tip], [rb, rb * 0.7, rb * 0.3], seg=6)
            for _ in range(int(rng.integers(1, 4))):                                       # foliage clumps around the tip
                c = tip + rng.normal(0, 0.6, 3) * np.array([1, 1, 0.6]); rr = rng.uniform(0.5, 1.2)
                B.blob(leaves, c, (rr, rr, rr * rng.uniform(0.6, 0.9)), seg=8, rough=0.3)
        top = trunk[-1]
        for _ in range(int(rng.integers(2, 5))):
            c = top + rng.normal(0, 0.7, 3); rr = rng.uniform(0.9, 1.8)
            B.blob(leaves, c, (rr, rr, rr * 0.8), seg=8, rough=0.3)

    def conifer(px, py, z0):
        h = rng.uniform(10, 22); r = rng.uniform(0.15, 0.4); bot = rng.uniform(2.8, 5.0)
        B.tube(barks['pine'], [(px, py, z0 - 0.3), (px, py, z0 + h * 0.5), (px, py, z0 + h)], [r * 1.2, r * 0.7, 0.04], seg=10)
        nw = int(rng.integers(9, 16)); rmax = rng.uniform(1.1, 1.9)
        for k in range(nw):
            f = k / nw; z = z0 + bot + (h - bot) * f + rng.normal(0, 0.1)
            rr = (1 - f) ** 0.9 * rmax * rng.uniform(0.8, 1.1) + 0.25
            B.cone(needles, (px + rng.normal(0, 0.05), py + rng.normal(0, 0.05), z), rr, rr * rng.uniform(0.7, 1.0), seg=16, jag=0.45, droop=0.3)

    def snag(px, py, z0):
        h = rng.uniform(3, 9); r = rng.uniform(0.12, 0.35)
        B.tube(deadwood, [(px, py, z0 - 0.3), (px + rng.normal(0, 0.1), py + rng.normal(0, 0.1), z0 + h)], [r, r * 0.6], seg=8, caps=True)

    for px, py, edge in pts:
        z0 = float(gz(px, py)); u = rng.random()
        if not edge and u < 0.05:
            snag(px, py, z0)
        elif u < 0.05 + conifer_frac:
            conifer(px, py, z0)
        else:
            broadleaf(px, py, z0, edge, barks['birch'] if rng.random() < birch_frac else barks['oak'])
        if edge:                                                                             # boundary undergrowth (closes the probes)
            B.blob(leaves, (px, py, z0 + 1.4), (2.6, 2.6, 2.0), seg=10, rough=0.35)

    A = S * S
    for _ in range(int(A / 120)):                                                            # fallen logs
        x, y = rng.uniform(4, S - 4, 2); az = rng.uniform(0, np.pi); ln = rng.uniform(2, 7); r = rng.uniform(0.12, 0.35)
        d = np.array([np.cos(az), np.sin(az), 0]) * ln / 2
        p0, p1 = np.array([x, y, 0]) - d, np.array([x, y, 0]) + d
        p0[2] = gz(p0[0], p0[1]) + r * 0.7; p1[2] = gz(p1[0], p1[1]) + r * 0.7
        B.tube(deadwood if rng.random() < 0.5 else barks['oak'], [p0, (p0 + p1) / 2, p1], r, seg=8, caps=True)
    for _ in range(int(A / 150)):                                                            # stumps
        x, y = rng.uniform(3, S - 3, 2); r = rng.uniform(0.2, 0.45)
        B.tube(barks['oak'], [(x, y, gz(x, y) - 0.2), (x, y, gz(x, y) + rng.uniform(0.2, 0.7))], [r * 1.2, r], seg=10, caps=True)
    for _ in range(int(A / 60)):                                                             # rocks
        x, y = rng.uniform(2, S - 2, 2); s = rng.uniform(0.15, 0.9)
        B.blob(rock, (x, y, gz(x, y)), (s * rng.uniform(0.8, 1.5), s, s * rng.uniform(0.4, 0.8)), seg=10, rough=0.35, flat_bottom=True)
    for _ in range(int(A / 18)):                                                             # bushes
        x, y = rng.uniform(2, S - 2, 2); s = rng.uniform(0.3, 0.9)
        B.blob(leaves, (x, y, gz(x, y) + s * 0.5), (s * 1.2, s, s * 0.8), seg=8, rough=0.35)
    # ferns: fans of fronds
    nf = int(A / 8); c = rng.uniform(2, S - 2, (nf, 2)); k = 9
    base = np.repeat(np.column_stack([c, gz(c[:, 0], c[:, 1])]), k, 0)
    az = rng.uniform(0, 2 * np.pi, nf * k); ln = rng.uniform(0.3, 0.8, nf * k)
    lean = np.stack([np.cos(az) * ln, np.sin(az) * ln, np.zeros_like(ln)], 1)
    B.blades(fern, base, ln * rng.uniform(0.3, 0.7, nf * k), rng.uniform(0.1, 0.18, nf * k), lean)
    # grass tufts
    nt = int(A * 6); c = rng.uniform(0.5, S - 0.5, (nt, 2)); k = 5
    base = np.repeat(np.column_stack([c, gz(c[:, 0], c[:, 1])]), k, 0) + np.column_stack([rng.normal(0, 0.04, (nt * k, 2)), np.zeros(nt * k)])
    hh = rng.uniform(0.12, 0.45, nt * k)
    B.blades(grass_blade, base, hh, rng.uniform(0.015, 0.035, nt * k), rng.normal(0, 0.08, (nt * k, 3)) * np.array([1, 1, 0]))

    overcast = rng.random() < 0.35
    if overcast:
        B.env = dict(background=(0.78, 0.8, 0.83), ambient=(0.75, 0.77, 0.8))
        sun = None
    else:
        el, az = np.radians(rng.uniform(20, 65)), rng.uniform(0, 2 * np.pi); D = 4000.0
        sun = (S / 2 + D * np.cos(el) * np.cos(az), S / 2 + D * np.cos(el) * np.sin(az), D * np.sin(el))
        E = rng.uniform(1.8, 2.6)
        B.light(sun, (1.0, 0.95, 0.85), E * D * D)
        B.env = dict(background=(0.45, 0.62, 0.92), ambient=(0.32, 0.37, 0.46))
    return B, dict(kind='forest', size=[S, S], spacing=spacing, trees=len(pts), conifer=round(float(conifer_frac), 2), season=str(season),
                   overcast=bool(overcast), dry=bool(dry))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--kind', required=True, choices=['warehouse', 'forest'])
    ap.add_argument('--count', type=int, default=1); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for k in range(a.count):
        rng = np.random.default_rng(a.seed * 1000 + k + 777)
        B, info = (warehouse if a.kind == 'warehouse' else forest)(rng)
        path = out / f'{a.kind}2-{a.seed:03d}-{k:03d}.glb'
        tris = B.write(path)
        print(path, json.dumps(info), f'{tris} tris', f'{path.stat().st_size / 1e6:.1f} MB', flush=True)
