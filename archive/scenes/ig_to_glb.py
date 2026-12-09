"""Infinigen OBJ export (baked DIFFUSE/NORMAL/ROUGHNESS maps) -> decimated GLB, with Blender's own glTF exporter.
 Run with the Infinigen venv's python (bpy 4.2):
    python ig_to_glb.py EXPORT_DIR/export_000.obj OUT.glb --tris 20000 [--tex 512]
Keeps the asset in metres, Z-up in Blender -> Y-up glTF (the exporter converts).
"""
import argparse, sys
from pathlib import Path
import bpy

ap = argparse.ArgumentParser(); ap.add_argument('obj'); ap.add_argument('out'); ap.add_argument('--tris', type=int, default=20000)
ap.add_argument('--tex', type=int, default=512)
a = ap.parse_args(sys.argv[1:])

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.obj_import(filepath=a.obj)
objs = [o for o in bpy.context.scene.objects if o.type == 'MESH']
total = sum(len(o.data.polygons) for o in objs)
tris0 = sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in objs)
ratio = min(1.0, a.tris / max(1, tris0))
for o in objs:
    bpy.context.view_layer.objects.active = o
    if ratio < 1.0:
        m = o.modifiers.new('dec', 'DECIMATE'); m.decimate_type = 'COLLAPSE'; m.ratio = ratio; m.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=m.name)
# shrink baked textures
for img in bpy.data.images:
    if img.size[0] > a.tex:
        img.scale(a.tex, a.tex)
    img.pack()
# drop the object's rotation/offset into the mesh so placement transforms are clean; base at z = 0
for o in objs:
    o.select_set(True)
bpy.context.view_layer.objects.active = objs[0]
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
zmin = min(min((o.matrix_world @ v.co).z for v in o.data.vertices) for o in objs)
for o in objs:
    for v in o.data.vertices:
        v.co.z -= zmin
tris1 = sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in objs)
bpy.ops.export_scene.gltf(filepath=a.out, export_format='GLB', export_image_format='JPEG', export_jpeg_quality=90,
                          export_apply=True, export_yup=True, export_normals=True, export_texcoords=True, use_selection=False)
print(f'{Path(a.obj).parent.parent.name}: {tris0} -> {tris1} tris, {len(bpy.data.images)} textures -> {a.out} ({Path(a.out).stat().st_size / 1e6:.1f} MB)')
