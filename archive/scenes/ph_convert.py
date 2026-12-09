"""Poly Haven glTF models (1k textures) -> self-contained, decimated GLBs for the scene generators.
Run with the Infinigen venv's python (bpy 4.2); one Blender process converts the whole list (skips existing outputs):
    python ph_convert.py SRC_DIR OUT_DIR [NAME:TRIS ...]      (TRIS = target triangles, 0 = keep)
Output OUT_DIR/NAME.glb: Y-up, metres, centred on x/y, base at z = 0, JPEG textures (max 1024 px), material names
prefixed with NAME (the renderer looks metallic-roughness maps up by material name), plus NAME.json
(tris, size xyz, alpha materials).
"""
import sys, json, os, time
from pathlib import Path
import bpy

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
src, out = Path(argv[0]), Path(argv[1]); out.mkdir(parents=True, exist_ok=True)
jobs = [(j.split(':')[0], int(j.split(':')[1]) if ':' in j else 0) for j in argv[2:]]
for name, target in jobs:
    dst = out / f'{name}.glb'
    if dst.exists():
        continue
    t0 = time.time()
    g = next((src / name).glob('*.gltf'), None)
    if g is None:
        print('missing', name, flush=True); continue
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(g))
    objs = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    for o in bpy.context.scene.objects:
        o.select_set(o.type == 'MESH')
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    def ntris():
        n = 0
        for o in objs:
            o.data.calc_loop_triangles(); n += len(o.data.loop_triangles)
        return n
    n0 = ntris()
    if target and n0 > target:
        r = target / n0
        for o in objs:
            m = o.modifiers.new('dec', 'DECIMATE'); m.ratio = r; m.use_collapse_triangulate = True
            bpy.context.view_layer.objects.active = o
            bpy.ops.object.modifier_apply(modifier=m.name)
    n1 = ntris()
    # centre on x/y, base at z = 0 (Blender Z-up)
    import mathutils
    vs = [o.matrix_world @ v.co for o in objs for v in o.data.vertices]
    lo = mathutils.Vector((min(v.x for v in vs), min(v.y for v in vs), min(v.z for v in vs)))
    hi = mathutils.Vector((max(v.x for v in vs), max(v.y for v in vs), max(v.z for v in vs)))
    off = mathutils.Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
    for o in objs:
        o.data.transform(mathutils.Matrix.Translation(-off))
    alpha = []
    for mat in list(bpy.data.materials):
        if mat.users and not mat.name.startswith(name + ':'):
            mat.name = f'{name}:{mat.name}'
    for img in bpy.data.images:
        if img.size[0] > 1024:
            img.scale(1024, max(1, img.size[1] * 1024 // img.size[0]))
    tmp = out / f'.{name}.tmp.glb'
    bpy.ops.export_scene.gltf(filepath=str(tmp), export_format='GLB', export_image_format='JPEG', export_jpeg_quality=88,
                              use_selection=True, export_yup=True, export_apply=True)
    os.replace(tmp, dst)
    d = hi - lo
    json.dump(dict(name=name, tris_src=n0, tris=n1, size=[d.x, d.y, d.z], licence='CC0-1.0 (Poly Haven)',
                   url=f'https://polyhaven.com/a/{name}'), open(out / f'{name}.json', 'w'), indent=1)
    print(f'{name}: {n0} -> {n1} tris, size {d.x:.2f} x {d.y:.2f} x {d.z:.2f} m, {time.time() - t0:.0f}s', flush=True)
print('CONVERT DONE', flush=True)
