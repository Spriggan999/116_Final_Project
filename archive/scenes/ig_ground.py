"""Forest-floor texture tile from Infinigen materials + scatters. Infinigen venv python:
    python ig_ground.py SEED OUT.png [--size 3.0] [--res 1024] [--soil soil|dirt|mud] [--leaves 70] [--season autumn]
          [--twigs] [--moss]
A size x size m ground patch (Infinigen Soil/Dirt/Mud shader + displacement) with GroundLeaves / GroundTwigs /
MossCover scatters is rendered straight down (orthographic Cycles, uniform white sky, so leaves cast soft contact
shadows) and made tileable (half-offset cross-fade). forest_ig.py uses OUT.png as ground texture (normal map derived
from luminance).
"""
import sys, os, time, argparse
_CWD = os.getcwd()
IG_ROOT = os.environ.get('IG_ROOT', '/var/tmp/realism-94445/ig'); os.chdir(IG_ROOT + '/infinigen/src')
import numpy as np
import bpy
from mathutils import Matrix
from infinigen.core import init
from infinigen.core.util.math import FixedSeed
from infinigen.core.util import blender as butil

ap = argparse.ArgumentParser(); ap.add_argument('seed', type=int); ap.add_argument('out')
ap.add_argument('--size', type=float, default=3.0); ap.add_argument('--res', type=int, default=1024)
ap.add_argument('--soil', default='soil'); ap.add_argument('--leaves', type=float, default=70)
ap.add_argument('--season', default='autumn'); ap.add_argument('--twigs', action='store_true'); ap.add_argument('--moss', action='store_true')
ap.add_argument('--samples', type=int, default=48)
a = ap.parse_args(sys.argv[1:])
a.out = os.path.join(_CWD, a.out)
T0 = time.time()
init.apply_gin_configs(["infinigen_examples/configs_indoor", "infinigen_examples/configs_nature"], configs=[], overrides=[], skip_unknown=True)
init.configure_blender()
butil.clear_scene()
scene = bpy.context.scene
# patch a bit larger than the rendered area so scatters / displacement reach the borders
pad = 1.25
bpy.ops.mesh.primitive_grid_add(x_subdivisions=300, y_subdivisions=300, size=a.size * pad, location=(0, 0, 0))
ground = bpy.context.active_object; ground.name = 'ground'
with FixedSeed(a.seed):
    if a.soil == 'dirt':
        from infinigen.assets.materials.terrain.dirt import Dirt as M
    elif a.soil == 'mud':
        from infinigen.assets.materials.terrain.mud import Mud as M
    else:
        from infinigen.assets.materials.terrain.soil import Soil as M
    M().apply(ground)
    if a.moss:
        from infinigen.assets.scatters.moss import MossCover
        MossCover().apply(ground)
    if a.leaves > 0:
        from infinigen.assets.scatters.ground_leaves import GroundLeaves
        GroundLeaves().apply(ground, density=a.leaves, season=a.season)
    if a.twigs:
        from infinigen.assets.scatters.ground_twigs import GroundTwigs
        GroundTwigs().apply(ground)
print(f'built in {time.time() - T0:.0f}s', flush=True)
cam_d = bpy.data.cameras.new('cam'); cam_d.type = 'ORTHO'; cam_d.ortho_scale = a.size
cam = bpy.data.objects.new('cam', cam_d); scene.collection.objects.link(cam)
cam.matrix_world = Matrix.Translation((0, 0, 5)); cam_d.clip_end = 20
scene.camera = cam
world = bpy.data.worlds.new('W'); scene.world = world; world.use_nodes = True
bg = world.node_tree.nodes.get('Background'); bg.inputs[0].default_value = (1, 1, 1, 1); bg.inputs[1].default_value = 1.0
scene.render.engine = 'CYCLES'; scene.cycles.device = 'CPU'; scene.cycles.samples = a.samples
try:
    scene.view_settings.view_transform = 'Standard'
except Exception:
    pass
scene.render.resolution_x = scene.render.resolution_y = a.res; scene.render.resolution_percentage = 100
scene.render.film_transparent = False
tmp = a.out + '.raw.png'
scene.render.filepath = tmp; scene.render.image_settings.file_format = 'PNG'; scene.render.image_settings.color_mode = 'RGB'
bpy.ops.render.render(write_still=True)
print(f'rendered in {time.time() - T0:.0f}s', flush=True)
img = bpy.data.images.load(tmp); W = img.size[0]
px = np.array(img.pixels[:], np.float32).reshape(W, W, 4)[::-1, :, :3]      # top row first
# tileable, separably: in x, cross-fade with the x-half-offset copy (its seam column sits where the weight is 1), then y
w1 = np.sin(np.linspace(0, np.pi, W)) ** 2
out = px * w1[None, :, None] + np.roll(px, W // 2, 1) * (1 - w1[None, :, None])
out = out * w1[:, None, None] + np.roll(out, W // 2, 0) * (1 - w1[:, None, None])
import imageio.v2 as iio
iio.imwrite(a.out, (np.clip(out, 0, 1) * 255).astype(np.uint8))
print(f'wrote {a.out} ({a.size} m tile) in {time.time() - T0:.0f}s', flush=True)
