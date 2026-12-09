"""Infinigen tree / bush -> renderer-friendly GLB. Run in the Infinigen venv (bpy 4.2):
    cd $IG_ROOT/infinigen && python ig_tree.py SEED Tree|Bush OUT.glb [--wood 25000] [--clump 24] [--season summer]

Infinigen's trees are nested instances (tree -> branch clusters -> twigs -> ~1 M-face leaves); realised they reach
~2e9 faces, which neither Blender's exporter nor the drone simulator's renderer can hold. Level of detail kept here:
  wood    the tree's own trunk/branch mesh + realised branch clusters' wood, decimated to --wood faces, Infinigen's
          procedural bark baked to DIFFUSE/ROUGHNESS/NORMAL textures with infinigen.tools.export.bake_object
  foliage every twig placement (thousands) becomes a small clump: the convex hull of that twig's leaves, decimated to
          --clump triangles, textured with an orthographic Cycles render of the real twig (its leaf colours and gaps)
Output: one GLB with two meshes (wood, foliage), base at z = 0, metres.
"""
import sys, os, math, time, argparse
IG_ROOT = os.environ.get('IG_ROOT', '/var/tmp/realism-94445/ig'); os.chdir(IG_ROOT + '/infinigen/src')
import numpy as np
import bpy, bmesh, gin
from mathutils import Matrix, Vector
from infinigen.core import init
from infinigen.core.util.math import FixedSeed
from infinigen.core.util import blender as butil

ap = argparse.ArgumentParser(); ap.add_argument('seed', type=int); ap.add_argument('kind'); ap.add_argument('out')
ap.add_argument('--wood', type=int, default=25000); ap.add_argument('--clump', type=int, default=24); ap.add_argument('--season', default=None)
ap.add_argument('--tex', type=int, default=1024); ap.add_argument('--twigtex', type=int, default=256)
a = ap.parse_args(sys.argv[1:])
T0 = time.time()
def log(*x):
    print(f'[{time.time() - T0:6.1f}s]', *x, flush=True)

init.apply_gin_configs(["infinigen_examples/configs_indoor", "infinigen_examples/configs_nature"], configs=[], overrides=[], skip_unknown=True)
init.configure_blender()
butil.clear_scene()
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
try:
    init.configure_render_cycles()
except Exception as e:
    log('cycles gpu config failed', e)
from infinigen.assets.objects.trees.generate import TreeFactory, BushFactory
from infinigen.tools import export as igx

with FixedSeed(a.seed):
    fac = TreeFactory(a.seed, season=a.season, fruit_chance=0.0) if a.kind == 'Tree' else BushFactory(a.seed)
    asset = fac.spawn_asset(a.seed)
    fac.finalize_assets(asset)
log('built', asset.name)

dg = bpy.context.evaluated_depsgraph_get()
twigs, branches = {}, {}           # source object name -> list of world matrices
for inst in dg.object_instances:
    if not inst.is_instance or inst.object.type != 'MESH':
        continue
    name = inst.object.original.name
    d = branches if name.startswith('BranchFactory') else twigs
    d.setdefault(name, []).append(np.array(inst.matrix_world, float))
log('twig placements', {k: len(v) for k, v in twigs.items()}, 'branch placements', {k: len(v) for k, v in branches.items()})


def mesh_from_eval(obj, name):
    """Realised copy of an object's evaluated own geometry (instances excluded) with its materials."""
    ev = obj.evaluated_get(dg)
    me = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=dg)
    o = bpy.data.objects.new(name, me); scene.collection.objects.link(o)
    return o


# ---------------------------------------------------------------------------------------------------- wood
wood = mesh_from_eval(asset, 'wood')
wood.matrix_world = asset.matrix_world.copy()
parts = [wood]
for name, mats in branches.items():
    src = mesh_from_eval(bpy.data.objects[name], f'br_{name}')
    for M in mats:
        o = src.copy(); o.data = src.data; scene.collection.objects.link(o); o.matrix_world = Matrix(M.tolist()); parts.append(o)
    src.matrix_world = Matrix(mats[0].tolist()) if mats else src.matrix_world
for o in bpy.context.selected_objects:
    o.select_set(False)
for o in parts:
    o.select_set(True)
bpy.context.view_layer.objects.active = wood
bpy.ops.object.make_single_user(object=True, obdata=True)
bpy.ops.object.join()
wood = bpy.context.view_layer.objects.active
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
f0 = len(wood.data.polygons)
dec = wood.modifiers.new('dec', 'DECIMATE'); dec.ratio = min(1.0, a.wood / max(1, f0)); dec.use_collapse_triangulate = True
bpy.ops.object.modifier_apply(modifier='dec')
log('wood faces', f0, '->', len(wood.data.polygons))
bakedir = __import__('pathlib').Path(IG_ROOT + f'/bake/{a.kind}{a.seed}'); bakedir.mkdir(parents=True, exist_ok=True)
for o in list(scene.objects):
    if o is not wood:
        o.hide_render = True
igx.bake_object(wood, bakedir, a.tex, False)
log('wood baked')

# ---------------------------------------------------------------------------------------------------- foliage
foliage_parts = []
leafmats = []
for k, (name, mats) in enumerate(twigs.items()):
    src = bpy.data.objects[name]
    tw = mesh_from_eval(src, f'twig{k}')
    tw.matrix_world = Matrix.Identity(4)
    V = np.array([v.co for v in tw.data.vertices], float)
    if len(V) < 4:
        continue
    # orthographic render of the twig along its thinnest axis -> clump texture
    c = V.mean(0); U, S, Wt = np.linalg.svd(V - c, full_matrices=False)
    ax_u, ax_v, ax_n = Wt[0], Wt[1], Wt[2]
    pu, pv = (V - c) @ ax_u, (V - c) @ ax_v
    half = 1.05 * max(np.abs(pu).max(), np.abs(pv).max())
    cam_d = bpy.data.cameras.new(f'cam{k}'); cam_d.type = 'ORTHO'; cam_d.ortho_scale = 2 * half
    cam = bpy.data.objects.new(f'cam{k}', cam_d); scene.collection.objects.link(cam)
    R = np.column_stack([ax_u, ax_v, ax_n])                                          # camera looks along -Z = -ax_n
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = c + ax_n * (3 * half + 1)
    cam.matrix_world = Matrix(M.tolist()); cam_d.clip_end = 10 * half + 10
    for o in scene.objects:
        o.hide_render = o is not tw
    scene.camera = cam
    scene.render.resolution_x = scene.render.resolution_y = a.twigtex; scene.render.resolution_percentage = 100
    scene.cycles.samples = 16
    scene.render.film_transparent = True
    world = scene.world or bpy.data.worlds.new('W'); scene.world = world; world.use_nodes = True
    bg = world.node_tree.nodes.get('Background')
    if bg:
        bg.inputs[0].default_value = (1, 1, 1, 1); bg.inputs[1].default_value = 1.0
    path = str(bakedir / f'twig{k}.png'); scene.render.filepath = path
    scene.render.image_settings.file_format = 'PNG'; scene.render.image_settings.color_mode = 'RGBA'
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(path)
    # fill transparent gaps with the mean leaf colour, darkened (gaps read as shadowed leaves)
    px = np.array(img.pixels[:], np.float32).reshape(a.twigtex, a.twigtex, 4)
    alpha = px[..., 3:4]
    mean = (px[..., :3] * alpha).sum((0, 1)) / max(1e-6, alpha.sum())
    px[..., :3] = px[..., :3] * alpha + (1 - alpha) * mean * 0.55; px[..., 3] = 1.0
    img.pixels[:] = px.reshape(-1).tolist(); img.pack()
    # clump = convex hull of the twig, decimated, slightly shrunk toward the leaf centroid
    bm = bmesh.new(); bm.from_mesh(tw.data)
    hull = bmesh.ops.convex_hull(bm, input=bm.verts)
    for g in hull.get('geom_interior', []) + hull.get('geom_unused', []):
        pass
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
    me = bpy.data.meshes.new(f'clump{k}'); bm.to_mesh(me); bm.free()
    cl = bpy.data.objects.new(f'clump{k}', me); scene.collection.objects.link(cl)
    dec = cl.modifiers.new('dec', 'DECIMATE'); dec.ratio = min(1.0, a.clump / max(1, len(me.polygons))); dec.use_collapse_triangulate = True
    bpy.context.view_layer.objects.active = cl; bpy.ops.object.modifier_apply(modifier='dec')
    for v in cl.data.vertices:
        p = np.array(v.co); v.co = Vector((c + (p - c) * 0.85).tolist())
    uvl = cl.data.uv_layers.new(name='UV')
    for poly in cl.data.polygons:
        for li in poly.loop_indices:
            p = np.array(cl.data.vertices[cl.data.loops[li].vertex_index].co) - c
            uvl.data[li].uv = (0.5 + (p @ ax_u) / (2 * half), 0.5 + (p @ ax_v) / (2 * half))
    mat = bpy.data.materials.new(f'leaves{k}'); mat.use_nodes = True
    nt = mat.node_tree; bsdf = nt.nodes['Principled BSDF']; tex = nt.nodes.new('ShaderNodeTexImage'); tex.image = img
    nt.links.new(tex.outputs['Color'], bsdf.inputs['Base Color']); bsdf.inputs['Roughness'].default_value = 0.8
    cl.data.materials.append(mat)
    # place a copy at every placement of this twig
    for M in mats:
        o = cl.copy(); o.data = cl.data; scene.collection.objects.link(o); o.matrix_world = Matrix(M.tolist()); foliage_parts.append(o)
    log(f'twig {k}: {len(V)} verts -> clump {len(cl.data.polygons)} tris x {len(mats)} placements')
for o in bpy.context.selected_objects:
    o.select_set(False)
if foliage_parts:
    for o in foliage_parts:
        o.select_set(True)
    bpy.context.view_layer.objects.active = foliage_parts[0]
    bpy.ops.object.make_single_user(object=True, obdata=True)
    bpy.ops.object.join()
    foliage = bpy.context.view_layer.objects.active; foliage.name = 'foliage'
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    keep = [wood, foliage]
else:
    keep = [wood]
for o in list(scene.objects):
    if o not in keep:
        bpy.data.objects.remove(o, do_unlink=True)
# base at z = 0, centred on the trunk
zmin = min(min(v.co.z for v in o.data.vertices) for o in keep)
for o in keep:
    o.data.transform(Matrix.Translation((0, 0, -zmin)))
    o.hide_render = False; o.hide_viewport = False; o.hide_set(False)
for img in bpy.data.images:
    if img.size[0] > 0:
        img.pack()
bpy.ops.export_scene.gltf(filepath=a.out, export_format='GLB', export_image_format='JPEG', export_jpeg_quality=90,
                          export_apply=True, export_yup=True, use_selection=False)
nt = sum(len(o.data.polygons) for o in keep)
H = max(max(v.co.z for v in o.data.vertices) for o in keep)
log(f'wrote {a.out}: {nt} faces, height {H:.1f} m, {os.path.getsize(a.out) / 1e6:.1f} MB')
