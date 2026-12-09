"""TRELLIS mesh NPZ (v, f, per-vertex colour) -> renderer-ready GLB asset. Infinigen venv (bpy 4.2):
    python l3d_to_glb.py IN.npz OUT.glb --name NAME --height H [--tris 8000] [--tex 512] [--kind warehouse_prop] [--src URL] [--licence L]
Steps: clean (merge by distance, drop small loose parts), orient (TRELLIS +Z up -> Blender Z up, front = -Y), scale to
height H metres, base at z = 0 and centred; copy -> decimate to TRIS -> smart-UV unwrap -> bake the high-poly vertex
colours onto the low-poly texture (Cycles EMIT, selected-to-active) -> GLB with a prefixed material name, roughness 0.8,
metallic 0. Writes OUT.json (name, tris, size, height, kind, source, licence) for the scene generators.
"""
import sys, json, argparse, time
from pathlib import Path
import numpy as np
import bpy, bmesh

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
ap = argparse.ArgumentParser(); ap.add_argument('inp'); ap.add_argument('out'); ap.add_argument('--name', required=True)
ap.add_argument('--height', type=float, required=True); ap.add_argument('--tris', type=int, default=8000); ap.add_argument('--tex', type=int, default=512)
ap.add_argument('--kind', default='warehouse_prop'); ap.add_argument('--src', default=''); ap.add_argument('--licence', default='')
ap.add_argument('--yaw', type=float, default=0.0)
a = ap.parse_args(argv)
t0 = time.time()
d = np.load(a.inp); v, f, c = d['v'].astype(np.float64), d['f'].astype(np.int64), d['c'].astype(np.float32)
c = np.clip(c, 0, 1) ** 2.2                 # TRELLIS colours are display (sRGB) values; colour attributes are linear
bpy.ops.wm.read_factory_settings(use_empty=True)
me = bpy.data.meshes.new('hi'); me.from_pydata(v.tolist(), [], f.tolist()); me.update()
col = me.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT')
col.data.foreach_set('color', np.concatenate([c, np.ones((len(c), 1), np.float32)], 1).ravel())
hi = bpy.data.objects.new('hi', me); bpy.context.scene.collection.objects.link(hi)
# clean: weld, keep big parts
bm = bmesh.new(); bm.from_mesh(me)
bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
parts = []
seen = set()
for fa in bm.faces:
    if fa.index in seen:
        continue
    stack = [fa]; comp = []
    seen.add(fa.index)
    while stack:
        x = stack.pop(); comp.append(x)
        for e in x.edges:
            for y in e.link_faces:
                if y.index not in seen:
                    seen.add(y.index); stack.append(y)
    parts.append(comp)
big = max(len(p) for p in parts)
kill = [fa for p in parts if len(p) < 0.02 * big for fa in p]
bmesh.ops.delete(bm, geom=kill, context='FACES')
bm.to_mesh(me); bm.free(); me.update()
# orient / scale: TRELLIS space is Y-up glTF-like? detect: the up axis is the one along which the image's vertical runs (z in TRELLIS)
P = np.array([vv.co[:] for vv in me.vertices])
lo, hi_ = P.min(0), P.max(0)
s = a.height / max(1e-6, hi_[2] - lo[2])
ctr = (lo + hi_) / 2
import mathutils
M = mathutils.Matrix.Rotation(np.radians(a.yaw), 4, 'Z') @ mathutils.Matrix.Scale(s, 4) @ mathutils.Matrix.Translation((-ctr[0], -ctr[1], -lo[2]))
me.transform(M); me.update()
# low poly copy
lo_me = me.copy(); low = bpy.data.objects.new(a.name, lo_me); bpy.context.scene.collection.objects.link(low)
n0 = sum(len(p.vertices) - 2 for p in lo_me.polygons)
if n0 > a.tris:
    m = low.modifiers.new('dec', 'DECIMATE'); m.ratio = a.tris / n0; m.use_collapse_triangulate = True
    bpy.context.view_layer.objects.active = low; low.select_set(True)
    bpy.ops.object.modifier_apply(modifier='dec')
for o in bpy.context.scene.objects:
    o.select_set(False)
bpy.context.view_layer.objects.active = low; low.select_set(True)
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.01); bpy.ops.object.mode_set(mode='OBJECT')
for p in lo_me.polygons:
    p.use_smooth = False
if lo_me.color_attributes:
    while lo_me.color_attributes:
        lo_me.color_attributes.remove(lo_me.color_attributes[0])
img = bpy.data.images.new(a.name + '_col', a.tex, a.tex, alpha=False)
mat = bpy.data.materials.new(f'{a.name}:body'); mat.use_nodes = True
nt = mat.node_tree; bsdf = nt.nodes['Principled BSDF']
tn = nt.nodes.new('ShaderNodeTexImage'); tn.image = img; nt.links.new(tn.outputs['Color'], bsdf.inputs['Base Color'])
bsdf.inputs['Roughness'].default_value = 0.8; bsdf.inputs['Metallic'].default_value = 0.0
nt.nodes.active = tn; lo_me.materials.append(mat)
# high-poly emission material from the colour attribute
hm = bpy.data.materials.new('hi'); hm.use_nodes = True; hn = hm.node_tree
for n in list(hn.nodes):
    if n.type != 'OUTPUT_MATERIAL':
        hn.nodes.remove(n)
ca = hn.nodes.new('ShaderNodeVertexColor'); ca.layer_name = 'Col'; em = hn.nodes.new('ShaderNodeEmission')
hn.links.new(ca.outputs['Color'], em.inputs['Color']); hn.links.new(em.outputs['Emission'], hn.nodes['Material Output'].inputs['Surface'])
me.materials.append(hm)
sc = bpy.context.scene; sc.render.engine = 'CYCLES'; sc.cycles.samples = 4; sc.cycles.device = 'CPU'
hi.select_set(True); low.select_set(True); bpy.context.view_layer.objects.active = low
diag = float(np.linalg.norm(hi_ - lo) * s)
bpy.ops.object.bake(type='EMIT', use_selected_to_active=True, cage_extrusion=0.01 * diag, max_ray_distance=0.03 * diag, margin=4)
img.pack()
bpy.data.objects.remove(hi, do_unlink=True)
for o in bpy.context.scene.objects:
    o.select_set(o == low)
bpy.ops.export_scene.gltf(filepath=a.out, export_format='GLB', use_selection=True, export_yup=True, export_image_format='JPEG',
                          export_apply=True, export_materials='EXPORT')
lo_me.calc_loop_triangles()
Pl = np.array([vv.co[:] for vv in lo_me.vertices]); size = (Pl.max(0) - Pl.min(0)).tolist()
info = dict(name=a.name, tris=len(lo_me.loop_triangles), tris_src=int(len(f)), size=size, height=a.height, kind=a.kind,
            url=a.src, licence=a.licence, generator='TRELLIS-image-large (MIT) via l3d_trellis.py', seconds=round(time.time() - t0, 1))
Path(a.out).with_suffix('.json').write_text(json.dumps(info, indent=1))
print('L3D', json.dumps(info), flush=True)
