"""Inspect a saved Infinigen tree .blend: objects, instance counts, twig leaf structure."""
import sys, collections
import numpy as np
import bpy, bmesh
bpy.ops.wm.open_mainfile(filepath=sys.argv[sys.argv.index('--') + 1] if '--' in sys.argv else sys.argv[1])
for o in bpy.data.objects:
    print(f'{o.name:40s} {o.type:6s} faces={len(o.data.polygons) if o.type == "MESH" else "-"} users_collection={[c.name for c in o.users_collection]} mods={[m.type for m in o.modifiers]} parent={o.parent.name if o.parent else None}')
dg = bpy.context.evaluated_depsgraph_get()
cnt = collections.Counter(); z = collections.defaultdict(list)
for inst in dg.object_instances:
    if inst.is_instance:
        cnt[inst.object.original.name] += 1; z[inst.object.original.name].append(inst.matrix_world.translation.z)
for k, c in cnt.most_common():
    print(f'inst {c:6d} {k} z {np.min(z[k]):.2f}..{np.max(z[k]):.2f} scale {np.mean(z[k]):.2f}')
for k in cnt:
    o = bpy.data.objects[k]
    if not k.startswith('BranchFactory'):
        me = o.evaluated_get(dg).to_mesh()
        bm = bmesh.new(); bm.from_mesh(me)
        bm.verts.ensure_lookup_table()
        # loose parts
        seen = set(); parts = []
        for v in bm.verts:
            if v.index in seen: continue
            stack = [v]; comp = []
            seen.add(v.index)
            while stack:
                u = stack.pop(); comp.append(u.index)
                for e in u.link_edges:
                    w = e.other_vert(u)
                    if w.index not in seen:
                        seen.add(w.index); stack.append(w)
            parts.append(comp)
        sizes = sorted(len(p) for p in parts)
        V = np.array([v.co for v in bm.verts])
        mats = collections.Counter(f.material_index for f in bm.faces)
        print(f'{k}: verts {len(V)} faces {len(bm.faces)} parts {len(parts)} part-size min/med/max {sizes[0]}/{sizes[len(sizes)//2]}/{sizes[-1]} bbox {V.min(0).round(2)} {V.max(0).round(2)} mats {dict(mats)} {[m.name for m in o.data.materials]}')
        ext = []
        for p in parts[:2000]:
            P = V[p]; ext.append(np.ptp(P, 0).max())
        print('   part extents (m) pct10/50/90', np.percentile(ext, [10, 50, 90]).round(3))
        bm.free()
