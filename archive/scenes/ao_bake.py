"""Blender Cycles ambient-occlusion bake onto a floor / ground surface of a scene GLB.
Run with the Infinigen venv python (bpy 4.2):
    python ao_bake.py SCENE.glb SURFACE.npz OUT.png [--res 2048] [--dist 3.0] [--samples 64] [--hide floor,ground,blade]
SURFACE.npz holds P (R, C, 3) grid vertex positions in renderer coordinates (Z up, metres); the bake mesh is that grid
lifted 3 mm, UV (c / (C-1), r / (R-1)) -> OUT.png row 0 = r = 0 (image is written top row = v 0, i.e. flipped for glTF).
Objects whose material name starts with one of --hide (comma list) are hidden (the original floor / ground / grass).
Output: 8-bit grayscale PNG, AO in 0..255 (1 = unoccluded), plus OUT.json with timings.
"""
import sys, json, time, argparse
import numpy as np
import bpy

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
ap = argparse.ArgumentParser(); ap.add_argument('scene'); ap.add_argument('surface'); ap.add_argument('out')
ap.add_argument('--res', default='2048'); ap.add_argument('--dist', type=float, default=3.0)
ap.add_argument('--samples', type=int, default=64); ap.add_argument('--hide', default='floor,ground,blade')
ap.add_argument("--lift", type=float, default=0.003)
a = ap.parse_args(argv)
t0 = time.time()
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=a.scene)
t_imp = time.time() - t0
hide = tuple(h for h in a.hide.split(',') if h)
nh = 0
for o in list(bpy.context.scene.objects):
    if o.type == 'LIGHT':
        bpy.data.objects.remove(o, do_unlink=True); continue
    if o.type != 'MESH':
        continue
    mats = [s.material.name for s in o.material_slots if s.material]
    if mats and any(m.split(':')[-1].startswith(hide) or m.startswith(hide) for m in mats):
        o.hide_render = True; nh += 1

S = np.load(a.surface); P = S['P'].astype(np.float64); R, C = P.shape[:2]
# renderer (x, y, z) Z-up == Blender world after glTF import (glTF Y-up -> Blender Z-up: (x, -z, y) -> same as renderer)
verts = [tuple(P[r, c] + (0, 0, a.lift)) for r in range(R) for c in range(C)]
faces = [(r * C + c, r * C + c + 1, (r + 1) * C + c + 1, (r + 1) * C + c) for r in range(R - 1) for c in range(C - 1)]
me = bpy.data.meshes.new('aobake'); me.from_pydata(verts, [], faces); me.update()
uv = me.uv_layers.new(name='UV')
for poly in me.polygons:
    for li in poly.loop_indices:
        vi = me.loops[li].vertex_index; r, c = divmod(vi, C)
        uv.data[li].uv = (c / (C - 1), r / (R - 1))
ob = bpy.data.objects.new('aobake', me); bpy.context.scene.collection.objects.link(ob)
if R * C > 4 and P[..., 2].ptp() > 0.01:
    for p in me.polygons:
        p.use_smooth = True
rx, ry = (int(v) for v in (a.res.split('x') if 'x' in a.res else (a.res, a.res)))
img = bpy.data.images.new('ao', rx, ry, alpha=False, float_buffer=False)
mat = bpy.data.materials.new('aobake'); mat.use_nodes = True
tn = mat.node_tree.nodes.new('ShaderNodeTexImage'); tn.image = img; mat.node_tree.nodes.active = tn
ob.data.materials.append(mat)

sc = bpy.context.scene; sc.render.engine = 'CYCLES'
dev = 'CPU'
try:
    prefs = bpy.context.preferences.addons['cycles'].preferences
    for kind in ('OPTIX', 'CUDA'):
        try:
            prefs.compute_device_type = kind; prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == kind]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == kind
                dev = kind; break
        except Exception:
            pass
except Exception:
    pass
sc.cycles.device = 'GPU' if dev != 'CPU' else 'CPU'
sc.cycles.samples = a.samples
if sc.world is None:
    sc.world = bpy.data.worlds.new('w')
sc.world.light_settings.distance = a.dist
for o in sc.objects:
    o.select_set(False)
ob.select_set(True); bpy.context.view_layer.objects.active = ob
t1 = time.time()
try:
    bpy.ops.object.bake(type='AO', margin=4, use_clear=True)
except Exception as e:
    if dev == 'CPU':
        raise
    print('GPU bake failed, CPU fallback:', e, flush=True); dev = 'CPU'; sc.cycles.device = 'CPU'
    bpy.ops.object.bake(type='AO', margin=4, use_clear=True)
t_bake = time.time() - t1
px = np.array(img.pixels[:], np.float32).reshape(ry, rx, 4)[..., 0]     # Blender rows bottom-up == v up == r up
import imageio.v2 as iio  # noqa
out = (np.clip(px, 0, 1) * 255 + 0.5).astype(np.uint8)
try:
    iio.imwrite(a.out, out)
except Exception:
    img2 = bpy.data.images.new('o', rx, ry); img2.pixels = np.repeat(px[..., None], 4, -1).ravel().tolist(); img2.filepath_raw = a.out; img2.file_format = 'PNG'; img2.save()
info = dict(import_s=round(t_imp, 1), bake_s=round(t_bake, 1), device=dev, hidden=nh, res=[rx, ry], dist=a.dist, samples=a.samples,
            mean=float(px.mean()), min=float(px.min()))
open(a.out.rsplit('.', 1)[0] + '.json', 'w').write(json.dumps(info))
print('AO', a.out, json.dumps(info), flush=True)
