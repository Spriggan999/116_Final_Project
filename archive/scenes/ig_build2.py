"""Build one Infinigen tree / bush and save it as a .blend (instances kept), so LOD export can be iterated without
rebuilding. Infinigen venv python:
    python ig_build.py SEED Tree|Bush|<module.Factory> OUT.blend [--season summer|autumn|winter|spring] [--pine 0.0]
e.g. kind = infinigen.assets.objects.small_plants.FernFactory (any AssetFactory; the asset is saved as IG_ASSET).
"""
import sys, os, time, argparse
IG_ROOT = os.environ.get('IG_ROOT', '/var/tmp/realism-94445/ig'); os.chdir(IG_ROOT + '/infinigen/src')
import bpy, gin
from infinigen.core import init
from infinigen.core.util.math import FixedSeed
from infinigen.core.util import blender as butil

ap = argparse.ArgumentParser(); ap.add_argument('seed', type=int); ap.add_argument('kind'); ap.add_argument('out')
ap.add_argument('--season', default=None); ap.add_argument('--pine', type=float, default=0.0)
a = ap.parse_args(sys.argv[1:])
T0 = time.time()
init.apply_gin_configs(["infinigen_examples/configs_indoor", "infinigen_examples/configs_nature"], configs=[],
                       overrides=[f'random_species.pine_chance={a.pine}'], skip_unknown=True)
init.configure_blender()
butil.clear_scene()
from infinigen.assets.objects.trees.generate import TreeFactory, BushFactory
if a.pine > 0:
    gin.bind_parameter("random_species.pine_chance", a.pine)   # the override above is dropped by skip_unknown (module not yet imported)
with FixedSeed(a.seed):
    if a.kind == 'Tree':
        fac = TreeFactory(a.seed, season=a.season, fruit_chance=0.0)
    elif a.kind == 'Bush':
        fac = BushFactory(a.seed)
    else:
        import importlib
        mod, cls = a.kind.rsplit('.', 1)
        fac = getattr(importlib.import_module(mod), cls)(a.seed)
    asset = fac.spawn_asset(a.seed)
    fac.finalize_assets(asset)
asset.name = 'IG_ASSET'
print(f'built {a.kind} {a.seed} in {time.time() - T0:.0f}s', flush=True)
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.out) if a.out.startswith('/') else a.out, compress=True)
print('saved', a.out, flush=True)
