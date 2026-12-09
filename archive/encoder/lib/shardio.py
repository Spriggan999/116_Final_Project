"""enc/lib/shardio.py (owner: encdata) -- codecs and shard reader/writer shared by enc/tools/* and enc/lib/dataset.py.
Trainers import enc/lib/dataset.py only. Conventions are specified in enc/FORMAT.md.

A shard is an uncompressed zip: PNG members '<clip:04d>/<name>_<frame>.png' + 'meta.json' (list of clip records).
A clip is N consecutive frames (default 5) of one camera, each with its own labels.
"""
import io, json, os, zipfile
from pathlib import Path
import numpy as np
import cv2

FORMAT_VERSION = 1
# flow status codes (identical to hyperlux FlowStatus); 255 = no label
FLOW_VALID, FLOW_MISS, FLOW_BEHIND, FLOW_OUT_OF_FRAME, FLOW_OCCLUDED, FLOW_NOLABEL = 0, 1, 2, 3, 4, 255
Z_MIN, Z_MAX = 0.02, 2000.0          # metres; depth outside (Z_MIN, Z_MAX) is stored as invalid (0)
_ZK = 65534.0 / np.log(Z_MAX / Z_MIN)
FLOW_SCALE = 32.0                    # stored flow = round(px * 32), int16


def enc_depth(z):
    """z-depth (metres along the optical axis) -> uint16, log scale (step 0.018 %); 0 = invalid (miss / sky / non-finite)."""
    z = np.asarray(z, np.float32)
    ok = np.isfinite(z) & (z > Z_MIN) & (z < Z_MAX)
    code = np.zeros(z.shape, np.uint16)
    code[ok] = (np.rint(np.log(z[ok] / Z_MIN) * _ZK) + 1).astype(np.uint16)
    return code


def dec_depth(code):
    """uint16 -> float32 metres, 0 where invalid."""
    z = (Z_MIN * np.exp((code.astype(np.float32) - 1.0) / _ZK)).astype(np.float32)
    z[code == 0] = 0.0
    return z


def enc_normals(n):
    """unit normals (H, W, 3) in the camera frame -> uint8 (1..255 per component); (0, 0, 0) = invalid."""
    n = np.asarray(n, np.float32)
    ok = np.isfinite(n).all(-1) & (np.abs(np.linalg.norm(n, axis=-1) - 1.0) < 0.2)
    code = np.clip(np.rint(n * 127.0) + 128.0, 1, 255).astype(np.uint8)
    code[~ok] = 0
    return code


def dec_normals(code):
    """uint8 -> (float32 unit normals (H, W, 3), valid mask)."""
    valid = code.any(-1)
    n = (code.astype(np.float32) - 128.0) / 127.0
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    n[~valid] = 0.0
    return n, valid


def enc_flow(f):
    """flow (H, W, 2) in pixels -> uint16 image (H, 2W): [u | v], value = round(px * 32) + 32768 (clipped to +-1023.97 px)."""
    q = np.clip(np.rint(np.nan_to_num(np.asarray(f, np.float32)) * FLOW_SCALE), -32767, 32767).astype(np.int32) + 32768
    return np.concatenate([q[..., 0], q[..., 1]], axis=1).astype(np.uint16)


def dec_flow(code):
    w = code.shape[1] // 2
    q = code.astype(np.float32) - 32768.0
    return np.stack([q[:, :w], q[:, w:]], -1) / FLOW_SCALE


def png(a, level=3):
    ok, buf = cv2.imencode('.png', a, [cv2.IMWRITE_PNG_COMPRESSION, level])
    assert ok
    return buf.tobytes()


def unpng(b):
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_UNCHANGED)


# name -> (encoder from the natural array, decoder).  rgb: (H, W, 3) uint8 RGB or (H, W) uint8 grey.
def _enc_rgb(a):
    a = np.asarray(a, np.uint8)
    return a if a.ndim == 2 else cv2.cvtColor(a, cv2.COLOR_RGB2BGR)


def _dec_rgb(a):
    return a if a.ndim == 2 else cv2.cvtColor(a, cv2.COLOR_BGR2RGB)


CODECS = {
    'rgb': (_enc_rgb, _dec_rgb),
    'depth': (enc_depth, dec_depth),
    'normals': (lambda n: enc_normals(n)[..., ::-1], lambda c: dec_normals(c[..., ::-1])),   # stored BGR-ordered so the PNG shows x=R
    'flow': (enc_flow, dec_flow),                       # forward flow frame k -> k+1 on the grid of frame k (member index k)
    'fstat': (lambda s: np.asarray(s, np.uint8), lambda c: c),
    'sem': (lambda s: np.asarray(s, np.uint16), lambda c: c),     # RAW source class ids; 65535 = no hit / unlabelled
    'inst': (lambda s: np.asarray(s, np.uint16), lambda c: c),    # instance ids, consistent within a clip; 0 = none
}


class ShardWriter:
    """w = ShardWriter(dir, prefix, clips_per_shard); w.add(record, arrays) ...; w.close()
    arrays: {name: list of per-frame natural arrays (None entries are skipped)}; record: json-able clip metadata."""

    def __init__(self, directory, prefix, clips_per_shard=64, start=0):
        self.dir = Path(directory); self.dir.mkdir(parents=True, exist_ok=True)
        self.prefix, self.per, self.n = prefix, clips_per_shard, start
        self.zip = None; self.records = []; self.paths = []

    def _open(self):
        self.path = self.dir / f'{self.prefix}-{self.n:04d}.zip'
        self.tmp = self.path.with_suffix('.tmp')
        self.zip = zipfile.ZipFile(self.tmp, 'w', zipfile.ZIP_STORED)
        self.records = []

    def add(self, record, arrays, pool=None):
        if self.zip is None:
            self._open()
        ci = len(self.records)
        jobs = [(f'{ci:04d}/{name}_{k}.png', CODECS[name][0], a) for name, frames in arrays.items() for k, a in enumerate(frames) if a is not None]
        enc = lambda j: (j[0], png(j[1](j[2])))
        for member, data in (pool.map(enc, jobs) if pool else map(enc, jobs)):
            self.zip.writestr(member, data)
        record = dict(record); record['members'] = sorted({name for name in arrays})
        self.records.append(record)
        if len(self.records) >= self.per:
            self._finish()

    def _finish(self):
        if self.zip is None:
            return
        # identical class-name tables are stored once per shard (records keep the table number)
        tables, keys = [], {}
        for r in self.records:
            if isinstance(r.get('sem_names'), dict):
                key = json.dumps(r['sem_names'], sort_keys=True)
                if key not in keys:
                    keys[key] = len(tables); tables.append(r['sem_names'])
                r['sem_names'] = keys[key]
        self.zip.writestr('meta.json', json.dumps({'format': FORMAT_VERSION, 'clips': self.records, 'sem_tables': tables}))
        self.zip.close(); os.replace(self.tmp, self.path)
        self.paths.append(self.path); self.zip = None; self.n += 1

    def close(self):
        if self.zip is not None and self.records:
            self._finish()
        elif self.zip is not None:
            self.zip.close(); os.remove(self.tmp); self.zip = None
        return self.paths


class Shard:
    """Random-access reader. s = Shard(path); s.clips (records); s.get(clip, name, frame) -> decoded array or None."""

    def __init__(self, path):
        self.path = str(path)
        self.zip = zipfile.ZipFile(self.path, 'r')
        meta = json.loads(self.zip.read('meta.json'))
        self.clips = meta['clips']
        for c in self.clips:                      # class-name tables stored once per shard
            if isinstance(c.get('sem_names'), int):
                c['sem_names'] = meta['sem_tables'][c['sem_names']]
        self.names = set(self.zip.namelist())

    def has(self, clip, name, frame):
        return f'{clip:04d}/{name}_{frame}.png' in self.names

    def get(self, clip, name, frame):
        member = f'{clip:04d}/{name}_{frame}.png'
        if member not in self.names:
            return None
        return CODECS[name][1](unpng(self.zip.read(member)))

    def close(self):
        self.zip.close()


# ---- geometry helpers (numpy) -------------------------------------------------------------------------------------------
def pixel_grid(h, w):
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    return u, v


def flow_from_depth(depth0, K0, K1, T_1_0, depth1=None, rel_tol=0.03, abs_tol=0.03):
    """Rigid (static-scene) forward flow 0 -> 1 from z-depth of frame 0, intrinsics (fx, fy, cx, cy) and X1 = T_1_0 X0.
    Returns flow (H, W, 2) float32 and status (H, W) uint8 with the renderer's codes. OCCLUDED needs depth1: the point is
    occluded when it lies behind frame 1's surface at its projection (all 4 neighbouring depths nearer by rel_tol / abs_tol)."""
    h, w = depth0.shape
    u, v = pixel_grid(h, w)
    z = depth0.astype(np.float32)
    miss = z <= 0
    zz = np.where(miss, 1.0, z)
    X = np.stack([(u - K0[2]) / K0[0] * zz, (v - K0[3]) / K0[1] * zz, zz], -1)
    R, t = np.asarray(T_1_0, np.float32)[:3, :3], np.asarray(T_1_0, np.float32)[:3, 3]
    Y = X @ R.T + t
    behind = Y[..., 2] <= 1e-4
    z1 = np.where(behind, 1.0, Y[..., 2])
    u1 = K1[0] * Y[..., 0] / z1 + K1[2]
    v1 = K1[1] * Y[..., 1] / z1 + K1[3]
    flow = np.stack([u1 - u, v1 - v], -1)
    status = np.zeros((h, w), np.uint8)
    oof = (u1 < -0.5) | (u1 > w - 0.5) | (v1 < -0.5) | (v1 > h - 0.5)
    if depth1 is not None:
        x0 = np.clip(np.floor(u1), 0, w - 1).astype(np.int32); y0 = np.clip(np.floor(v1), 0, h - 1).astype(np.int32)
        x1 = np.clip(x0 + 1, 0, w - 1); y1 = np.clip(y0 + 1, 0, h - 1)
        d = np.stack([depth1[y0, x0], depth1[y0, x1], depth1[y1, x0], depth1[y1, x1]])
        d = np.where(d <= 0, np.inf, d)                       # sky / miss in frame 1 never occludes
        occ = (z1 > d.max(0) * (1 + rel_tol) + abs_tol) & np.isfinite(d.max(0))
        status[occ] = FLOW_OCCLUDED
    status[oof] = FLOW_OUT_OF_FRAME
    status[behind] = FLOW_BEHIND
    status[miss] = FLOW_MISS
    flow[miss | behind] = 0
    return flow.astype(np.float32), status


def normals_from_depth(depth, K):
    """Camera-frame unit normals from z-depth by central differences of the back-projected points, oriented towards the
    camera (n . ray < 0). Returns (normals (H, W, 3), valid): valid where the 4 neighbours have depth."""
    h, w = depth.shape
    u, v = pixel_grid(h, w)
    X = np.stack([(u - K[2]) / K[0] * depth, (v - K[3]) / K[1] * depth, depth], -1)
    dx = np.zeros_like(X); dy = np.zeros_like(X)
    dx[:, 1:-1] = X[:, 2:] - X[:, :-2]; dy[1:-1] = X[2:] - X[:-2]
    n = np.cross(dx, dy)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    n[(n * X).sum(-1) > 0] *= -1
    valid = np.zeros((h, w), bool)
    valid[1:-1, 1:-1] = (depth[1:-1, 1:-1] > 0) & (depth[1:-1, 2:] > 0) & (depth[1:-1, :-2] > 0) & (depth[2:, 1:-1] > 0) & (depth[:-2, 1:-1] > 0)
    return n.astype(np.float32), valid
