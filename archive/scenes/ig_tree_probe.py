"""Probe an Infinigen tree: build it, count evaluated instances per source object (no realisation).
    cd $IG_ROOT/infinigen && python ig_tree_probe.py SEED [Tree|Bush]
"""
import sys, time, collections, os
IG_ROOT = os.environ.get('IG_ROOT', '/var/tmp/realism-94445/ig'); os.chdir(IG_ROOT + '/infinigen/src')
import bpy, gin
from infinigen.core import init
from infinigen.core.util.math import FixedSeed
from infinigen.core.util import blender as butil

seed = int(sys.argv[1]); kind = sys.argv[2] if len(sys.argv) > 2 else 'Tree'
init.apply_gin_configs(["infinigen_examples/configs_indoor", "infinigen_examples/configs_nature"], configs=[], overrides=[], skip_unknown=True)
init.configure_blender()
butil.clear_scene()
from infinigen.assets.objects.trees.generate import TreeFactory, BushFactory
t = time.time()
with FixedSeed(seed):
    fac = TreeFactory(seed, fruit_chance=0.0) if kind == 'Tree' else BushFactory(seed)
    asset = fac.spawn_asset(seed)
    fac.finalize_assets(asset)
print('built in', round(time.time() - t, 1), 's; asset', asset.name, asset.type, flush=True)
dg = bpy.context.evaluated_depsgraph_get()
cnt = collections.Counter(); faces = {}
t = time.time(); n = 0
for inst in dg.object_instances:
    n += 1
    if inst.is_instance:
        o = inst.object
        key = o.original.name if o.original else o.name
        cnt[key] += 1
        if key not in faces and o.type == 'MESH':
            faces[key] = len(o.data.polygons)
    if n % 200000 == 0:
        print('...', n, round(time.time() - t, 1), 's', flush=True)
    if time.time() - t > 600:
        print('stopped after 600 s'); break
print('instances', n, 'in', round(time.time() - t, 1), 's')
for k, c in cnt.most_common(40):
    print(f'  {c:9d} x {faces.get(k, "?")} faces  {k}')
base = asset.evaluated_get(dg)
print('base mesh faces (no instances):', len(base.data.polygons) if base.type == 'MESH' else base.type)
print('total realised faces ~', sum(c * (faces.get(k) or 0) for k, c in cnt.items()))
