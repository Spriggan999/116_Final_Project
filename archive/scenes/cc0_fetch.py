"""Download CC0 assets (Poly Haven textures / models / tonemapped HDRI panoramas, ambientCG materials) for scenegen3 /
forest_ig2. Resumable: files that exist are skipped, downloads go to *.part then rename.
    python cc0_fetch.py [--root /var/tmp/realism-94445/assets_cc0] [--only NAME ...]
Every URL fetched is appended to ROOT/sources.tsv (asset, licence, url). Poly Haven and ambientCG assets are CC0 1.0.
"""
import argparse, io, json, os, sys, time, urllib.request, zipfile
from pathlib import Path

UA = {'User-Agent': 'scene-asset-fetch/1.0'}
PH_TEX = {  # name: resolution
    # warehouse
    'hangar_concrete_floor': '2k', 'concrete_floor_worn_001': '2k', 'worn_concrete_floor': '2k', 'smooth_concrete_floor': '2k',
    'concrete_block_wall': '1k', 'concrete_block_wall_02': '1k', 'corrugated_iron_02': '1k', 'worn_corrugated_iron': '1k',
    'factory_wall': '1k', 'box_profile_metal_sheet': '1k', 'painted_metal_shutter': '1k', 'metal_plate': '1k',
    'blue_metal_plate': '1k', 'rusty_metal_sheet': '1k', 'plywood': '1k', 'wood_planks': '1k', 'weathered_planks': '1k',
    'raw_plank_wall': '1k', 'painted_concrete': '1k',
    # forest
    'forest_leaves_02': '2k', 'forest_leaves_04': '2k', 'forest_floor': '2k', 'forrest_ground_01': '2k',
    'leaves_forest_ground': '2k', 'brown_mud_leaves_01': '2k', 'forest_ground_04': '2k', 'dry_decay_leaves': '2k',
    'pine_bark': '1k', 'knotted_pine_bark': '1k', 'bark_brown_02': '1k', 'bark_willow': '1k', 'mossy_rock': '1k',
}
PH_MODELS = [
    # warehouse props
    'Barrel_01', 'Barrel_02', 'barrel_03', 'cardboard_box_01', 'wooden_crate_01', 'wooden_crate_02', 'plastic_crate_01',
    'plastic_crate_03', 'hand_truck', 'korean_fire_extinguisher_01', 'metal_trash_can', 'industrial_storage_cart', 'tool_cart',
    'WetFloorSign_01', 'hanging_industrial_lamp', 'mounted_fluorescent_lights', 'modular_airduct_circular_01',
    'portable_generator', 'propane_tank', 'old_tyre', 'utility_box_01', 'worn_metal_rack', 'steel_frame_shelves_01',
    'industrial_pastic_container', 'metal_jerrycan', 'portable_welding_cart', 'fire_alarm', 'wooden_military_crate',
    'metal_tool_chest', 'power_box_01', 'small_lpg_tank', 'wooden_ladder',
    # forest
    'rock_moss_set_01', 'rock_moss_set_02', 'tree_stump_01', 'tree_stump_02', 'dead_tree_trunk', 'dead_tree_trunk_02',
    'root_cluster_01', 'boulder_01', 'stone_01', 'rock_07', 'rock_09', 'dry_branches_medium_01', 'pine_roots', 'fern_02',
]
PH_HDRI = ['green_sanctuary', 'monks_forest', 'epping_forest_01', 'river_walk_2', 'phalzer_forest_01', 'forest_slope',
           'misty_pines', 'niederwihl_forest', 'hochsal_forest', 'muddy_autumn_forest', 'schachen_forest', 'woods']
ACG = ['Cardboard001', 'Cardboard002', 'Cardboard004']


def get(url, dst, log):
    dst = Path(dst)
    if dst.exists() and dst.stat().st_size > 0:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + '.part')
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(tmp, 'wb') as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            os.replace(tmp, dst)
            log.write(f'{dst.relative_to(ROOT)}\tCC0-1.0\t{url}\n'); log.flush()
            return True
        except Exception as e:
            print('  retry', url, e, flush=True); time.sleep(3 * (attempt + 1))
    raise RuntimeError(f'failed {url}')


def api(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.load(r)


ap = argparse.ArgumentParser(); ap.add_argument('--root', default='/var/tmp/realism-94445/assets_cc0'); ap.add_argument('--only', nargs='*')
a = ap.parse_args(); ROOT = Path(a.root); ROOT.mkdir(parents=True, exist_ok=True)
log = open(ROOT / 'sources.tsv', 'a')
want = (lambda n: not a.only or n in a.only)
for name, res in PH_TEX.items():
    if not want(name):
        continue
    d = ROOT / 'polyhaven' / 'textures' / name
    if (d / 'done').exists():
        continue
    f = api(f'https://api.polyhaven.com/files/{name}')
    for key, fn in (('Diffuse', 'diff'), ('nor_gl', 'nor_gl'), ('arm', 'arm')):
        if key in f and res in f[key]:
            get(f[key][res]['jpg']['url'], d / f'{fn}.jpg', log)
    (d / 'done').write_text('ok'); print('tex', name, flush=True)
for name in PH_MODELS:
    if not want(name):
        continue
    d = ROOT / 'polyhaven' / 'models' / name
    if (d / 'done').exists():
        continue
    f = api(f'https://api.polyhaven.com/files/{name}')['gltf']['1k']['gltf']
    get(f['url'], d / Path(f['url']).name, log)
    for rel, inc in f['include'].items():
        get(inc['url'], d / rel, log)
    (d / 'done').write_text('ok'); print('model', name, flush=True)
for name in PH_HDRI:
    if not want(name):
        continue
    d = ROOT / 'polyhaven' / 'hdris'
    f = api(f'https://api.polyhaven.com/files/{name}')
    if get(f['tonemapped']['url'], d / f'{name}.jpg', log):
        print('hdri', name, flush=True)
for name in ACG:
    if not want(name):
        continue
    d = ROOT / 'ambientcg' / name
    if (d / 'done').exists():
        continue
    url = f'https://ambientcg.com/get?file={name}_1K-JPG.zip'
    z = ROOT / 'ambientcg' / f'{name}_1K-JPG.zip'
    get(url, z, log)
    with zipfile.ZipFile(z) as zf:
        for m in zf.namelist():
            if m.lower().endswith('.jpg') and '/' not in m and '..' not in m:
                (d).mkdir(parents=True, exist_ok=True); (d / m).write_bytes(zf.read(m))
    z.unlink(); (d / 'done').write_text('ok'); print('acg', name, flush=True)
print('ALL DONE', flush=True)
