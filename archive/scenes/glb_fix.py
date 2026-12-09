"""Copy GLB assets with two renderer fixes:
  1. material names prefixed with the file stem (hyperlux looks metallic-roughness maps up by material NAME, so
     identical names in different assets of one scene collide);
  2. grayscale roughness maps used as metallicRoughnessTexture are rebuilt as (R=255, G=rough, B=0): otherwise the
     blue channel reads as metalness and bark / rock renders dark and tinted.
Optional --leafgain: multiply the leaf-pad atlas (dark Infinigen pine needles). Optional --bark: desaturate the wood base colour toward a natural grey-brown (Infinigen bakes are often red / purple).
    python glb_fix.py OUT_DIR IN.glb [IN.glb ...] [--bark 0.6]
Sidecar IN.json files are copied.
"""
import argparse, json, os, shutil, struct, sys
from pathlib import Path
import numpy as np
import cv2


def read(p):
    b = Path(p).read_bytes(); n = struct.unpack('<I', b[12:16])[0]; j = json.loads(b[20:20 + n])
    m = struct.unpack('<I', b[20 + n:24 + n])[0]; return j, bytearray(b[28 + n:28 + n + m])


def write(p, j, blob):
    while len(blob) % 4:
        blob.append(0)
    j['buffers'] = [dict(byteLength=len(blob))]
    js = json.dumps(j, separators=(',', ':')).encode(); js += b' ' * ((4 - len(js) % 4) % 4)
    tmp = str(p) + '.tmp'
    with open(tmp, 'wb') as f:
        f.write(struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(js) + 8 + len(blob))); f.write(struct.pack('<I4s', len(js), b'JSON')); f.write(js)
        f.write(struct.pack('<I4s', len(blob), b'BIN\x00')); f.write(bytes(blob))
    os.replace(tmp, p)


def img_get(j, blob, i):
    v = j['bufferViews'][j['images'][i]['bufferView']]; o = v.get('byteOffset', 0)
    return cv2.imdecode(np.frombuffer(bytes(blob[o:o + v['byteLength']]), np.uint8), cv2.IMREAD_COLOR)


def img_put(j, blob, i, bgr):
    enc = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
    while len(blob) % 4:
        blob.append(0)
    j['bufferViews'].append(dict(buffer=0, byteOffset=len(blob), byteLength=len(enc))); blob.extend(enc)
    j['images'][i]['bufferView'] = len(j['bufferViews']) - 1; j['images'][i]['mimeType'] = 'image/jpeg'


def fix(src, dst, bark=0.0, leafgain=1.0):
    j, blob = read(src); stem = Path(dst).stem
    done = set()
    for m in j.get('materials', []):
        if not m['name'].startswith(stem + ':'):
            m['name'] = f'{stem}:{m["name"]}'
        pbr = m.get('pbrMetallicRoughness', {})
        mr = pbr.get('metallicRoughnessTexture')
        if mr is not None:
            ii = j['textures'][mr['index']]['source']
            if ii not in done:
                a = img_get(j, blob, ii)
                if np.abs(a[..., 0].astype(int) - a[..., 1]).mean() < 3:          # grayscale -> not packed yet
                    g = a[..., 1]
                    img_put(j, blob, ii, np.stack([np.zeros_like(g), g, np.full_like(g, 255)], -1)); done.add(ii)
            pbr['metallicFactor'] = 0.0
        if bark > 0 and 'leaves' not in m['name'] and 'baseColorTexture' in pbr:
            ii = j['textures'][pbr['baseColorTexture']['index']]['source']
            if ii not in done:
                a = img_get(j, blob, ii).astype(np.float32)
                lum = a.mean(-1, keepdims=True)
                target = lum / max(1.0, lum.mean()) * np.array([62, 78, 92], np.float32)   # BGR grey-brown bark
                img_put(j, blob, ii, np.clip(a * (1 - bark) + target * bark, 0, 255).astype(np.uint8)); done.add(ii)
        if leafgain != 1.0 and 'leaves' in m['name'] and 'baseColorTexture' in pbr:
            ii = j['textures'][pbr['baseColorTexture']['index']]['source']
            if ii not in done:
                img_put(j, blob, ii, np.clip(img_get(j, blob, ii).astype(np.float32) * leafgain, 0, 255).astype(np.uint8)); done.add(ii)
    write(dst, j, blob)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('files', nargs='+'); ap.add_argument('--bark', type=float, default=0.0); ap.add_argument('--leafgain', type=float, default=1.0)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for f in a.files:
        d = out / Path(f).name
        fix(f, d, a.bark if Path(f).name.startswith(('tree_', 'bush_')) else 0.0, a.leafgain)
        js = Path(f).with_suffix('.json')
        if js.exists() and js.resolve() != (out / js.name).resolve():
            shutil.copy(js, out / js.name)
        print('fixed', d, flush=True)
