"""Merge asset GLBs into a base scene GLB as instances (each asset's meshes stored once, placed by node transforms).


    from glb_merge import merge
    merge(base_glb, out_glb, placements)   # placements: list of (asset_glb_path, (x, y, z) Z-up metres, yaw rad, scale)
Positions are in the scene's Z-up frame (scenegen convention); written as glTF Y-up nodes.
"""
import json, struct, math
from pathlib import Path
import numpy as np


def read_glb(path):
    b = Path(path).read_bytes()
    assert b[:4] == b'glTF'
    n = struct.unpack('<I', b[12:16])[0]; j = json.loads(b[20:20 + n])
    off = 20 + n
    blob = b''
    if off < len(b):
        m = struct.unpack('<I', b[off:off + 4])[0]; blob = b[off + 8:off + 8 + m]
    return j, bytearray(blob)


def write_glb(path, j, blob):
    while len(blob) % 4:
        blob.append(0)
    j['buffers'] = [dict(byteLength=len(blob))]
    js = json.dumps(j, separators=(',', ':')).encode(); js += b' ' * ((4 - len(js) % 4) % 4)
    with open(path, 'wb') as f:
        f.write(struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(js) + 8 + len(blob)))
        f.write(struct.pack('<I4s', len(js), b'JSON')); f.write(js)
        f.write(struct.pack('<I4s', len(blob), b'BIN\x00')); f.write(bytes(blob))


def append_asset(j, blob, a, ablob):
    """Copy an asset's buffers/images/textures/materials/meshes into (j, blob); returns its mesh indices (with node-local matrices)."""
    while len(blob) % 4:
        blob.append(0)
    base = len(blob); blob.extend(ablob)
    nv, na, ni, nt, nm, nme, ns = (len(j.setdefault(k, [])) for k in ('bufferViews', 'accessors', 'images', 'textures', 'materials', 'meshes', 'samplers'))
    for v in a.get('bufferViews', []):
        v = dict(v); v['buffer'] = 0; v['byteOffset'] = v.get('byteOffset', 0) + base; j['bufferViews'].append(v)
    for acc in a.get('accessors', []):
        acc = dict(acc)
        if 'bufferView' in acc:
            acc['bufferView'] += nv
        j['accessors'].append(acc)
    for im in a.get('images', []):
        im = dict(im)
        if 'bufferView' in im:
            im['bufferView'] += nv
        j['images'].append(im)
    for s in a.get('samplers', []):
        j['samplers'].append(dict(s))
    for t in a.get('textures', []):
        t = dict(t)
        if 'source' in t:
            t['source'] += ni
        if 'sampler' in t:
            t['sampler'] += ns
        j['textures'].append(t)

    def fix_tex(d):
        if isinstance(d, dict):
            for k, v in d.items():
                if k.endswith('Texture') and isinstance(v, dict) and 'index' in v:
                    v['index'] += nt
                else:
                    fix_tex(v)
    for m in a.get('materials', []):
        m = json.loads(json.dumps(m)); fix_tex(m); m['doubleSided'] = True; j['materials'].append(m)
    for me in a.get('meshes', []):
        me = json.loads(json.dumps(me))
        for p in me['primitives']:
            p['attributes'] = {k: v + na for k, v in p['attributes'].items()}
            if 'indices' in p:
                p['indices'] += na
            if 'material' in p:
                p['material'] += nm
            p.pop('targets', None)
        j['meshes'].append(me)
    # the asset's own node transforms (Blender exports one node per object), flattened to (mesh, matrix)
    out = []
    def walk(ni_, M):
        nd = a['nodes'][ni_]
        L = node_matrix(nd); W = M @ L
        if 'mesh' in nd:
            out.append((nd['mesh'] + nme, W))
        for c in nd.get('children', []):
            walk(c, W)
    for r in a['scenes'][a.get('scene', 0)]['nodes']:
        walk(r, np.eye(4))
    return out


def node_matrix(nd):
    if 'matrix' in nd:
        return np.array(nd['matrix'], float).reshape(4, 4).T
    T = np.eye(4); T[:3, 3] = nd.get('translation', [0, 0, 0])
    x, y, z, w = nd.get('rotation', [0, 0, 0, 1])
    R = np.eye(4); R[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    S = np.diag(list(nd.get('scale', [1, 1, 1])) + [1])
    return T @ R @ S


def merge(base, out, placements):
    j, blob = read_glb(base)
    cache = {}
    nodes = j['nodes']; roots = j['scenes'][j.get('scene', 0)]['nodes']
    used_ext = set(j.get('extensionsUsed', []))
    for asset, pos, yaw, scale in placements:
        if asset not in cache:
            a, ab = read_glb(asset)
            used_ext |= set(a.get('extensionsUsed', []))
            cache[asset] = append_asset(j, blob, a, ab)
        x, y, z = pos
        # Z-up placement -> glTF Y-up: translation (x, z, -y); yaw about Z-up = rotation about +Y in glTF
        P = np.eye(4); P[:3, 3] = [x, z, -y]
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.eye(4); R[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        Sm = np.diag([scale, scale, scale, 1.0])
        for mesh, L in cache[asset]:
            M = P @ R @ Sm @ L
            nodes.append(dict(mesh=mesh, matrix=[float(v) for v in M.T.reshape(-1)]))
            roots.append(len(nodes) - 1)
    if used_ext:
        j['extensionsUsed'] = sorted(used_ext)
    write_glb(out, j, blob)
    return len(placements)
