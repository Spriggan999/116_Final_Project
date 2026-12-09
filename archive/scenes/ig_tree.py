"""Infinigen tree / bush -> renderer-friendly GLB. Run in the Infinigen venv (bpy 4.2):
    python ig_build.py SEED Tree|Bush X.blend [--season summer]        # build once, instances kept (~30 s - minutes)
    python ig_tree.py X.blend OUT.glb [--wood 12000] [--branch 250] [--groups 0 (auto) --foliage 40000] [--rim 5] [--tex 1024] [--padtex 256]
(ig_tree_v0_clumps.py = the first version: build + convex-hull clumps.)

Infinigen's trees are nested instances (tree -> branch clusters -> twigs -> realised leaves); realised they reach
~2e9 faces, which neither Blender's exporter nor the drone simulator's renderer can hold. Level of detail kept here:
  wood    trunk/branch mesh decimated to --wood faces + the (few) unique branch-cluster meshes decimated to --branch
          faces each and copied to every placement; Infinigen's procedural bark baked to base-colour/roughness/normal
          textures (infinigen.tools.export.bake_object).
  foliage each unique twig's leaves are split into --groups clusters (k-means on leaf centroids); each cluster becomes a
          solid "leaf pad": the convex hull of its leaves in the cluster's best-fit plane, simplified to --rim corners,
          fanned from a slightly domed centre (rim tris). The pad is textured with an orthographic Cycles render of
          exactly those leaves (gaps filled with a darker mean leaf colour); all pad renders go in one atlas.
          Every twig placement (thousands) gets a copy of its twig's pads. Normals are bent outward from the crown
          centre (soft canopy shading).
Output: one GLB (wood + foliage meshes), base at z = 0, metres, plus OUT.json with triangle counts and heights
(lowest foliage) for the scene generator.
"""
import sys, os, math, time, argparse, json
from pathlib import Path
import numpy as np
import bpy, bmesh
from mathutils import Matrix, Vector

ap = argparse.ArgumentParser(); ap.add_argument('blend'); ap.add_argument('out')
ap.add_argument('--wood', type=int, default=12000); ap.add_argument('--branch', type=int, default=250)
ap.add_argument('--groups', type=int, default=0, help='pads per twig (0 = auto from --foliage)')
ap.add_argument('--foliage', type=int, default=40000, help='target foliage triangles when --groups 0'); ap.add_argument('--rim', type=int, default=5)
ap.add_argument('--tex', type=int, default=1024); ap.add_argument('--padtex', type=int, default=256)
ap.add_argument('--dome', type=float, default=0.25); ap.add_argument('--bend', type=float, default=0.6)
ap.add_argument('--maxtwigs', type=int, default=0, help='keep at most this many twig placements (0 = all)')
ap.add_argument('--nobake', action='store_true')
ap.add_argument('--prune', type=float, default=0.0, help='self-pruning (negative = fraction of the crown top): drop twigs / branch clusters / side-branch wood below this height (m above the tree origin)')
a = ap.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:])
IG_ROOT = os.environ.get('IG_ROOT', '/var/tmp/realism-94445/ig')
T0 = time.time()
def log(*x):
    print(f'[{time.time() - T0:6.1f}s]', *x, flush=True)

bpy.ops.wm.open_mainfile(filepath=a.blend)
sys.path.insert(0, IG_ROOT + '/infinigen/src')
scene = bpy.context.scene
asset = bpy.data.objects['IG_ASSET']
dg = bpy.context.evaluated_depsgraph_get()
twigs, branches = {}, {}           # source object name -> list of world matrices
for inst in dg.object_instances:
    if not inst.is_instance or inst.object.type != 'MESH':
        continue
    name = inst.object.original.name
    d = branches if name.startswith('BranchFactory') else twigs
    d.setdefault(name, []).append(np.array(inst.matrix_world, float))
log('twig placements', {k: len(v) for k, v in twigs.items()}, 'branch placements', {k: len(v) for k, v in branches.items()})
rng = np.random.default_rng(0)
plant = not twigs and not branches        # e.g. a fern: no instances -> the whole asset is one "twig", no wood
if plant:
    twigs = {asset.name: [np.array(asset.matrix_world, float)]}
    log('plant mode: whole asset -> leaf pads')
if a.prune < 0:          # fraction of the highest twig placement
    a.prune = -a.prune * max(M[2, 3] for v in twigs.values() for M in v)
if a.prune > 0:
    twigs = {k: [M for M in v if M[2, 3] >= a.prune] for k, v in twigs.items()}
    branches = {k: [M for M in v if M[2, 3] >= a.prune] for k, v in branches.items()}
    log('pruned below', a.prune, 'm: twigs', {k: len(v) for k, v in twigs.items()}, 'branches', {k: len(v) for k, v in branches.items()})
if a.maxtwigs and sum(len(v) for v in twigs.values()) > a.maxtwigs:
    f = a.maxtwigs / sum(len(v) for v in twigs.values())
    twigs = {k: [M for M in v if rng.random() < f] for k, v in twigs.items()}
    log('subsampled twigs to', {k: len(v) for k, v in twigs.items()})


def mesh_from_eval(obj, name):
    """Realised copy of an object's evaluated own geometry (instances excluded) with its materials."""
    ev = obj.evaluated_get(dg)
    me = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=dg)
    o = bpy.data.objects.new(name, me); scene.collection.objects.link(o)
    return o


def select_only(objs, active=None):
    bpy.context.view_layer.update()
    for o in list(bpy.context.view_layer.objects):
        if o is not None:
            o.select_set(False)
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = active or objs[0]


def ntris(o):
    o.data.calc_loop_triangles(); return len(o.data.loop_triangles)


def decimate(o, target):
    """Collapse-decimate to about `target` triangles."""
    n0 = ntris(o)
    if n0 > target:
        select_only([o])
        if n0 > 1500000:          # huge remeshed trunks: a fast weld (vertex clustering) first, collapse is O(n log n) but slow
            w = o.modifiers.new('weld', 'WELD'); w.merge_threshold = 0.025 if n0 < 5e6 else 0.04
            bpy.ops.object.modifier_apply(modifier=w.name)
            log('  weld', n0, '->', ntris(o))
            n0w = ntris(o)
            if n0w <= target:
                return n0, n0w
            m = o.modifiers.new('dec', 'DECIMATE'); m.ratio = target / n0w; m.use_collapse_triangulate = True
            bpy.ops.object.modifier_apply(modifier=m.name)
            return n0, ntris(o)
        m = o.modifiers.new('dec', 'DECIMATE'); m.ratio = target / n0; m.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=m.name)
    return n0, ntris(o)


# ---------------------------------------------------------------------------------------------------- wood
def make_wood():
    global a
    wood = mesh_from_eval(asset, 'wood'); wood.matrix_world = asset.matrix_world.copy()
    if a.prune > 0:
        # side branches below the prune height: faces far from the trunk centre line (per 0.25 m slice) are deleted
        me = wood.data
        cen = np.zeros(len(me.polygons) * 3); me.polygons.foreach_get('center', cen); cen = cen.reshape(-1, 3)
        co = np.zeros(len(me.vertices) * 3); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
        sel = np.zeros(len(cen), bool)
        for z0 in np.arange(co[:, 2].min(), a.prune, 0.25):
            vs = co[(co[:, 2] >= z0) & (co[:, 2] < z0 + 0.25)]
            if len(vs) < 8:
                continue
            c = np.median(vs[:, :2], 0); d = np.linalg.norm(vs[:, :2] - c, axis=1); r = np.percentile(d, 30)
            fs = (cen[:, 2] >= z0) & (cen[:, 2] < z0 + 0.25)
            sel |= fs & (np.linalg.norm(cen[:, :2] - c, axis=1) > 1.8 * r + 0.05)
        me.vertices.foreach_set('select', np.zeros(len(me.vertices), bool)); me.edges.foreach_set('select', np.zeros(len(me.edges), bool))
        me.polygons.foreach_set('select', sel)
        select_only([wood]); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_mode(type='FACE')
        bpy.ops.mesh.delete(type='FACE'); bpy.ops.object.mode_set(mode='OBJECT')
        log('pruned trunk faces', int(sel.sum()))
    log('trunk', decimate(wood, a.wood))
    parts = [wood]
    for name, mats in branches.items():
        src = mesh_from_eval(bpy.data.objects[name], f'br_{name}')
        log('branch', name, decimate(src, a.branch))
        for M in mats:
            o = src.copy(); o.data = src.data; scene.collection.objects.link(o); o.matrix_world = Matrix(M.tolist()); parts.append(o)
        bpy.data.objects.remove(src, do_unlink=True)
    select_only(parts, wood)
    bpy.ops.object.make_single_user(object=True, obdata=True)
    bpy.ops.object.join()
    wood = bpy.context.view_layer.objects.active; wood.name = 'wood'
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    # one bark material is enough (branch clusters carry copies of it): fewer bake targets, one texture set
    while len(wood.data.materials) > 1:
        wood.data.materials.pop(index=len(wood.data.materials) - 1)
    for p in wood.data.polygons:
        p.material_index = 0
    log('wood faces', len(wood.data.polygons), 'material', [m.name for m in wood.data.materials if m])
    bakedir = Path(IG_ROOT) / 'bake' / Path(a.out).stem; bakedir.mkdir(parents=True, exist_ok=True)

    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 16
    try:
        scene.view_settings.view_transform = 'Standard'
    except Exception:
        pass
    if not a.nobake:
        for o in list(scene.objects):
            o.hide_render = o is not wood
        from infinigen.tools import export as igx
        igx.bake_object(wood, bakedir, a.tex, False)
        log('wood baked')



    return wood

bakedir = Path(IG_ROOT) / 'bake' / Path(a.out).stem; bakedir.mkdir(parents=True, exist_ok=True)
scene.render.engine = 'CYCLES'; scene.cycles.device = 'CPU'; scene.cycles.samples = 16
try:
    scene.view_settings.view_transform = 'Standard'
except Exception:
    pass
wood = None if plant else make_wood()

# ---------------------------------------------------------------------------------------------------- foliage
def hull2d(P):
    P = sorted(map(tuple, P))
    if len(P) < 3:
        return np.array(P)
    def cross(o, a_, b):
        return (a_[0] - o[0]) * (b[1] - o[1]) - (a_[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in P:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(P):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return np.array(lo[:-1] + up[:-1])


def simplify(H, k):
    """Visvalingam: drop the corner with the smallest triangle area until k corners remain."""
    H = list(map(np.asarray, H))
    while len(H) > k:
        n = len(H)
        ar = [abs(np.cross(H[i] - H[i - 1], H[(i + 1) % n] - H[i - 1])) for i in range(n)]
        H.pop(int(np.argmin(ar)))
    return np.array(H)


def kmeans(X, k, it=30):
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(it):
        L = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), 1)
        C = np.array([X[L == j].mean(0) if (L == j).any() else C[j] for j in range(k)])
    return L


world = bpy.data.worlds.new('W'); scene.world = world; world.use_nodes = True
bg = world.node_tree.nodes.get('Background'); bg.inputs[0].default_value = (1, 1, 1, 1); bg.inputs[1].default_value = 1.0
scene.render.film_transparent = True
scene.render.resolution_x = scene.render.resolution_y = a.padtex; scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'; scene.render.image_settings.color_mode = 'RGBA'

if a.groups <= 0:
    ntw = max(1, sum(len(v) for v in twigs.values()))
    a.groups = int(np.clip(round(a.foliage / (a.rim * ntw)), 1, 12))
    log('pads per twig', a.groups)
pads = []          # per unique twig: (name, list of dict(V twig-local, UV tile-local, F, tile index))
tiles = []         # rendered RGBA arrays
for k, (name, mats) in enumerate(twigs.items()):
    src = bpy.data.objects[name]
    tw = mesh_from_eval(src, f'twig{k}'); tw.matrix_world = Matrix.Identity(4)
    me = tw.data
    leafmat = [i for i, m in enumerate(me.materials) if m is not None and 'bark' not in m.name.lower()]
    bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table(); bm.verts.ensure_lookup_table()
    # leaves = connected face islands with a leaf material
    seen = set(); leaves = []
    for f in bm.faces:
        if f.material_index not in leafmat or f.index in seen:
            continue
        stack = [f]; seen.add(f.index); comp = []
        while stack:
            g = stack.pop(); comp.append(g.index)
            for e in g.edges:
                for h in e.link_faces:
                    if h.index not in seen and h.material_index in leafmat:
                        seen.add(h.index); stack.append(h)
        leaves.append(comp)
    co = np.zeros(len(me.vertices) * 3); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    fverts = [list(p.vertices) for p in me.polygons]
    leafV = [np.unique(np.concatenate([fverts[i] for i in comp])) for comp in leaves]
    cent = np.array([co[v].mean(0) for v in leafV]) if leaves else np.zeros((0, 3))
    log(f'twig {k} {name}: {len(me.polygons)} faces, {len(leaves)} leaves, {len(mats)} placements')
    if len(leaves) == 0:
        bm.free(); continue
    G = min(a.groups, len(leaves))
    L = kmeans(cent, G) if G > 1 else np.zeros(len(leaves), int)
    twig_pads = []
    for g in range(G):
        idx = np.nonzero(L == g)[0]
        if len(idx) == 0:
            continue
        P = co[np.unique(np.concatenate([leafV[i] for i in idx]))]
        c = P.mean(0); _, _, Wt = np.linalg.svd(P - c, full_matrices=False)
        u, v, n = Wt[0], Wt[1], Wt[2]
        Q = np.stack([(P - c) @ u, (P - c) @ v], 1)
        H = simplify(hull2d(Q), a.rim)
        half = 1.02 * np.abs(Q).max()
        # separate object with just this group's leaves for the render
        fidx = set(int(i) for j in idx for i in leaves[j])
        bmg = bm.copy(); bmg.faces.ensure_lookup_table()
        bmesh.ops.delete(bmg, geom=[f for f in bmg.faces if f.index not in fidx], context='FACES')
        mg = bpy.data.meshes.new(f'g{k}_{g}'); bmg.to_mesh(mg); bmg.free()
        for m in me.materials:
            mg.materials.append(m)
        og = bpy.data.objects.new(f'g{k}_{g}', mg); scene.collection.objects.link(og)
        cam_d = bpy.data.cameras.new('cam'); cam_d.type = 'ORTHO'; cam_d.ortho_scale = 2 * half
        cam = bpy.data.objects.new('cam', cam_d); scene.collection.objects.link(cam)
        R = np.column_stack([u, v, n]); M = np.eye(4); M[:3, :3] = R; M[:3, 3] = c + n * (2 * half + 1)
        cam.matrix_world = Matrix(M.tolist()); cam_d.clip_start = 0.01; cam_d.clip_end = 4 * half + 2
        for o in scene.objects:
            o.hide_render = o is not og
        scene.camera = cam
        path = str(bakedir / f'pad{k}_{g}.png'); scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(path); W_ = img.size[0]
        px = np.array(img.pixels[:], np.float32).reshape(W_, W_, 4); bpy.data.images.remove(img)
        al = px[..., 3:4]
        mean = (px[..., :3] * al).sum((0, 1)) / max(1e-6, al.sum())
        px[..., :3] = px[..., :3] * al + (1 - al) * mean * 0.5; px[..., 3] = 1.0
        tiles.append(px)
        # pad mesh: domed fan; dome towards the side the leaves lean to
        sgn = 1.0 if np.mean((P - c) @ n) >= 0 else -1.0
        ext = np.linalg.norm(H, axis=1).mean()
        V = [c + n * sgn * a.dome * ext] + [c + h[0] * u + h[1] * v for h in H]
        UV = [(0.5, 0.5)] + [(0.5 + h[0] / (2 * half), 0.5 + h[1] / (2 * half)) for h in H]
        F = [(0, 1 + i, 1 + (i + 1) % len(H)) for i in range(len(H))]
        twig_pads.append(dict(V=np.array(V), UV=np.array(UV), F=np.array(F), tile=len(tiles) - 1))
        log(f'  pad {g}: {len(idx)} leaves, extent {2 * half:.2f} m, {len(F)} tris')
        bpy.data.objects.remove(og, do_unlink=True); bpy.data.objects.remove(cam, do_unlink=True)
    bm.free()
    pads.append((name, twig_pads))
    bpy.data.objects.remove(tw, do_unlink=True)

# atlas (Blender image rows start at the bottom: tile (r, c) occupies rows r*T..(r+1)*T from the bottom)
nt = len(tiles); cols = int(math.ceil(math.sqrt(max(1, nt)))); rows = int(math.ceil(nt / cols)) if nt else 1
T = a.padtex
atlas = np.zeros((rows * T, cols * T, 4), np.float32); atlas[..., 3] = 1
for i, px in enumerate(tiles):
    r_, c_ = divmod(i, cols); atlas[r_ * T:(r_ + 1) * T, c_ * T:(c_ + 1) * T] = px
img = bpy.data.images.new('leaf_atlas', cols * T, rows * T); img.pixels[:] = atlas.reshape(-1).tolist()
img.filepath_raw = str(bakedir / 'leaf_atlas.png'); img.file_format = 'PNG'; img.save(); img.pack()

# all placements -> one foliage mesh (numpy)
Vall, Fall, UVall = [], [], []; base = 0
twig_pos = np.concatenate([np.array([M[:3, 3] for M in mats]) for name, mats in twigs.items()]) if twigs else np.zeros((0, 3))
crown_c = twig_pos.mean(0) - np.array([0, 0, 0.25 * np.ptp(twig_pos[:, 2])]) if len(twig_pos) else np.zeros(3)
for name, tp in pads:
    mats = np.array(twigs[name])
    for p in tp:
        r_, c_ = divmod(p['tile'], cols)
        uv = np.stack([(c_ + p['UV'][:, 0]) / cols, (r_ + p['UV'][:, 1]) / rows], 1)
        Vh = np.c_[p['V'], np.ones(len(p['V']))]
        W = np.einsum('kij,nj->kni', mats[:, :3, :], Vh)                       # (placements, nv, 3)
        nv = len(p['V'])
        Vall.append(W.reshape(-1, 3))
        Fall.append((p['F'][None] + base + nv * np.arange(len(mats))[:, None, None]).reshape(-1, 3))
        UVall.append(np.tile(uv, (len(mats), 1)))
        base += nv * len(mats)
keep = [wood] if wood is not None else []
if Vall:
    Vall = np.concatenate(Vall); Fall = np.concatenate(Fall); UVall = np.concatenate(UVall)
    me = bpy.data.meshes.new('foliage')
    me.from_pydata(Vall.tolist(), [], Fall.tolist()); me.update()
    uvl = me.uv_layers.new(name='UV')
    loops_v = np.zeros(len(me.loops), int); me.loops.foreach_get('vertex_index', loops_v)
    uvl.data.foreach_set('uv', UVall[loops_v].reshape(-1))
    # outward-bent normals
    fn = np.zeros(len(me.polygons) * 3); me.polygons.foreach_get('normal', fn); fn = fn.reshape(-1, 3)
    out = Vall[loops_v] - crown_c; out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
    fl = fn[np.repeat(np.arange(len(me.polygons)), 3)]; fl = fl * np.sign((fl * out).sum(1, keepdims=True) + 1e-9)
    ln = (1 - a.bend) * fl + a.bend * out; ln /= np.linalg.norm(ln, axis=1, keepdims=True) + 1e-9
    me.normals_split_custom_set(ln.tolist())
    mat = bpy.data.materials.new('leaves'); mat.use_nodes = True
    ntr = mat.node_tree; bsdf = ntr.nodes['Principled BSDF']; tex = ntr.nodes.new('ShaderNodeTexImage'); tex.image = img
    ntr.links.new(tex.outputs['Color'], bsdf.inputs['Base Color']); bsdf.inputs['Roughness'].default_value = 0.85
    me.materials.append(mat)
    foliage = bpy.data.objects.new('foliage', me); scene.collection.objects.link(foliage)
    keep.append(foliage)
log('foliage tris', len(Fall) if len(Vall) else 0)
for o in list(scene.objects):
    if o not in keep:
        bpy.data.objects.remove(o, do_unlink=True)
zmin = min(min(v.co.z for v in o.data.vertices) for o in keep)
for o in keep:
    o.data.transform(Matrix.Translation((0, 0, -zmin)))
    o.hide_render = False; o.hide_viewport = False
select_only(keep)
bpy.ops.export_scene.gltf(filepath=a.out, export_format='GLB', export_image_format='JPEG', export_jpeg_quality=90,
                          export_apply=False, export_yup=True, use_selection=True, export_normals=True, export_texcoords=True)
tris = {o.name: sum(len(p.vertices) - 2 for p in o.data.polygons) for o in keep}
info = dict(file=a.out, blend=a.blend, tris=tris, total=sum(tris.values()),
            height=float(max(max(v.co.z for v in o.data.vertices) for o in keep)),
            foliage_min_z=float(min(v.co.z for v in keep[-1].data.vertices)) if keep and keep[-1].name.startswith('foliage') else None,
            twigs=sum(len(v) for v in twigs.values()), seconds=round(time.time() - T0), args=vars(a))
json.dump(info, open(os.path.splitext(a.out)[0] + '.json', 'w'), indent=1)
log(f'wrote {a.out}: {info["tris"]} height {info["height"]:.1f} foliage_min_z {info["foliage_min_z"]}, {os.path.getsize(a.out) / 1e6:.1f} MB')
