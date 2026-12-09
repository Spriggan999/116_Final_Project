"""Copies of asset GLBs with smaller textures.

hyperlux (OptiX backend) uploads every texture once PER PLACED MESH (no sharing between instances), so ~900 props with
1k PBR maps (3 x 4 MB each) exhaust the 16 GB GPU and the BVH build then fails with OptiX error 7001 ("outputBuffer
is 0") - this, not the triangle count alone, is what limited v3 scenes. Textures are resized so that their longest side
is at most `max_px` (chosen from the asset size: the drone camera is 320 px wide).
    python glb_lowtex.py OUT_DIR IN.glb [...] [--small 256] [--mid 512] [--big 1024]
"""
import argparse, json, shutil
from pathlib import Path
import numpy as np
import cv2
from glb_fix import read, write


def lowtex(src, dst, max_px, atlas_px=None):
    j, blob = read(src)
    n = 0
    for i, im in enumerate(j.get('images', [])):
        v = j['bufferViews'][im['bufferView']]; o = v.get('byteOffset', 0)
        raw = bytes(blob[o:o + v['byteLength']])
        a = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        cap = atlas_px if (atlas_px and i >= 3) else max_px            # Infinigen trees: images 0-2 bark set, 3 = leaf atlas
        if a is None or max(a.shape[:2]) <= cap:
            continue
        f = cap / max(a.shape[:2])
        a = cv2.resize(a, (max(4, int(a.shape[1] * f)), max(4, int(a.shape[0] * f))), interpolation=cv2.INTER_AREA)
        png = im.get('mimeType') == 'image/png' or (a.ndim == 3 and a.shape[2] == 4)
        enc = cv2.imencode('.png' if png else '.jpg', a, [] if png else [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        while len(blob) % 4:
            blob.append(0)
        j['bufferViews'].append(dict(buffer=0, byteOffset=len(blob), byteLength=len(enc))); blob.extend(enc)
        im['bufferView'] = len(j['bufferViews']) - 1; im['mimeType'] = 'image/png' if png else 'image/jpeg'
        n += 1
    # drop unreferenced bytes: rebuild the buffer from the views in use
    used = sorted({im['bufferView'] for im in j.get('images', [])} | {a['bufferView'] for a in j.get('accessors', []) if 'bufferView' in a})
    nb = bytearray(); remap = {}
    for vi in used:
        v = j['bufferViews'][vi]; o = v.get('byteOffset', 0)
        while len(nb) % 4:
            nb.append(0)
        nv = dict(v); nv['byteOffset'] = len(nb); nb.extend(blob[o:o + v['byteLength']]); remap[vi] = len(remap); j.setdefault('_nv', []).append(nv)
    j['bufferViews'] = j.pop('_nv')
    for im in j.get('images', []):
        im['bufferView'] = remap[im['bufferView']]
    for a in j.get('accessors', []):
        if 'bufferView' in a:
            a['bufferView'] = remap[a['bufferView']]
    write(dst, j, nb)
    return n


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('files', nargs='+')
    ap.add_argument('--small', type=int, default=256); ap.add_argument('--mid', type=int, default=512); ap.add_argument('--big', type=int, default=1024)
    ap.add_argument('--tree', type=int, default=0, help='bark maps of tree_/bush_ assets (leaf atlas capped at 1024)')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for f in a.files:
        f = Path(f); js = f.with_suffix('.json')
        meta = json.loads(js.read_text()) if js.exists() else {}
        size = max(meta.get('size', [2.0])) if 'size' in meta else meta.get('height', 2.0)
        mp = a.small if size < 1.0 else a.mid if size < 4.0 else a.big
        tree = a.tree and f.name.startswith(('tree_', 'bush_'))
        if tree:
            mp = a.tree
        n = lowtex(f, out / f.name, mp, 1024 if tree else None)
        if js.exists():
            meta['max_tex'] = mp; (out / js.name).write_text(json.dumps(meta, indent=1))
        print(f.name, 'size', round(float(size), 2), 'max_px', mp, 'resized', n, f'{f.stat().st_size / 1e6:.1f} -> {(out / f.name).stat().st_size / 1e6:.1f} MB', flush=True)
